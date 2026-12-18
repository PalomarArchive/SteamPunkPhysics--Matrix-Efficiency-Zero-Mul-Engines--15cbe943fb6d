/*
 * Cross-Platform (Windows & POSIX Linux) C11 Thread-Pool, Windows 11 EcoQoS Unthrottler,
 * and Dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) PTX Bridge linking pure-Rust
 * `zero_mul_t4_core` and pure-Rust `t4_zero_mul_sm70.ptx` (`nvptx64-nvidia-cuda`, `SM 7.0+`)
 * into `zero_mul_bf16_rust.dll` (Windows) and `libzero_mul_bf16_rust.so` (Linux).
 */

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#define T4_API __declspec(dllexport)
#define CUDA_CB __stdcall
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#define T4_API __attribute__((visibility("default")))
#define CUDA_CB
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define T4_OK                    0
#define T4_ERR_BAD_ARGUMENT      1
#define T4_ERR_ALLOCATION_FAILED 2
#define T4_ERR_NONFINITE         3
#define T4_ERR_CUDA              4
#define T4_ERR_OVERFLOW          5

#define T4_COL_FLAG_AFFINE_BIAS  0x80000000u

typedef struct T4Plan T4Plan;
typedef struct IncidenceSource IncidenceSource;
typedef struct IncidenceZPanel IncidenceZPanel;
typedef struct IncidenceHybridPlan IncidenceHybridPlan;
typedef struct CsdHornerT5RustPlan CsdHornerT5RustPlan;
typedef struct Cb12Plan Cb12Plan;
typedef struct Cb10Plan Cb10Plan;
typedef struct Odd128Plan Odd128Plan;
#define T4_CB10_DEVICE_VIEW_DECLARED

typedef struct CompiledBank {
    uint32_t num_rows;
    uint32_t row_start;
} CompiledBank;

typedef struct CompiledRow {
    uint16_t e_min;
    uint16_t max_rel_shift;
    uint8_t  nnz_bits;
    uint8_t  pad0;
    uint16_t pad1;
    uint32_t slot_base;
    uint32_t item_start;
    uint32_t item_count;
} CompiledRow;

typedef struct CsdPlane {
    uint32_t packed;
} CsdPlane;

_Static_assert(sizeof(CompiledRow) == 20u, "CompiledRow ABI size must be 20 bytes");
_Static_assert(sizeof(CsdPlane) == 4u, "CsdPlane ABI size must be 4 bytes");

typedef struct T4PlanInfo {
    uint32_t num_banks;
    uint32_t total_rows;
    uint32_t columns;
    uint32_t num_blocks4;
    uint32_t slots_is_u16;
    uint32_t num_planes;
    uint32_t num_slots;
    uint32_t min_nonempty_row_extra;
    uint32_t max_nonempty_row_extra;
    uint32_t pad_u32;
    uint64_t raw_weight_bytes;
    uint64_t packed_plan_bytes;
    uint64_t allocated_struct_bytes;
    uint64_t shared_table_additions_per_drive;
    uint64_t reused_trit_merges;
    uint64_t total_nonzero_weights;
    uint64_t total_active_planes;
    uint64_t multi_col_slots;
    uint64_t single_col_slots;
} T4PlanInfo;

typedef struct T4Counters {
    uint64_t input_words_decoded;
    uint64_t input_nonzero_words;
    uint64_t shared_precompute_additions;
    uint64_t plane_slot_additions;
    uint64_t table_reads;
    uint64_t horner_shifts;
    uint64_t plane_fold_additions;
    uint64_t final_scale_shifts;
    uint64_t general_multiplications;
    uint64_t rows_fast64;
    uint64_t rows_fast128;
    uint64_t rows_full576;
} T4Counters;

typedef struct T4PlanDeviceView {
    uint32_t            num_banks;
    uint32_t            total_rows;
    uint32_t            columns;
    uint32_t            eff_columns;
    uint32_t            has_affine_bias;
    uint32_t            num_blocks4;
    uint32_t            slots_is_u16;
    uint32_t            has_nonempty_row;
    uint32_t            min_nonempty_row_extra;
    uint32_t            max_nonempty_row_extra;
    uint32_t            num_planes;
    uint32_t            num_slots;
    const CompiledBank *banks_ptr;
    const CompiledRow  *rows_ptr;
    const CsdPlane     *planes_ptr;
    const uint16_t     *slots_u16_ptr;
    const uint32_t     *slots_u32_ptr;
} T4PlanDeviceView;

typedef struct IncidenceCounters {
    uint64_t multiplications;
    uint64_t additions;
    uint64_t divisions;
    uint64_t total_scalar_ops;
} IncidenceCounters;

typedef struct IncidenceHybridInfo {
    uint32_t dimension;
    uint32_t m_rows;
    uint32_t n_cols;
    uint32_t pad0;
    uint64_t retained_u_nnz;
    uint64_t unique_u_magnitudes;
    uint64_t retained_v_nnz;
    uint64_t retained_incidence_taps;
    uint64_t retained_exceptions;
    uint64_t total_retained_parameters;
    int64_t  c_denominator;
    uint64_t response_adds_per_col;
} IncidenceHybridInfo;

typedef struct IncidenceSourceView {
    uint32_t        dimension;
    uint32_t        n_cols;
    uint32_t        q_slice;
    uint32_t        pad0;
    uint64_t        fast_b_bound;
    const uint32_t *rep_z_row_prev_ptr;
    const uint32_t *rep_z_row_top_ptr;
    uint64_t        i32_b_bound;
    uint64_t        response_adds_per_vec;
    uint32_t        stage_id_off[8];
    const uint32_t *stage_row_idx_ptr;
} IncidenceSourceView;

typedef struct IncidenceDeviceView {
    uint32_t        dimension;
    uint32_t        n_cols;
    uint32_t        q_slice;
    uint32_t        m_rows;
    uint32_t        has_u;
    uint32_t        has_v;
    uint32_t        has_incidence;
    uint32_t        has_e;
    uint32_t        all_params_fit_i64;
    uint32_t        max_row_bound_bits;
    uint32_t        v_nnz;
    uint32_t        c_nnz;
    uint32_t        e_nnz;
    uint32_t        pad_u32;
    int64_t         c_denom;
    uint64_t        fast_b_bound;
    const uint32_t *rep_z_row_prev_ptr;
    const uint32_t *rep_z_row_top_ptr;
    const int64_t  *u_vec_ptr;
    const uint32_t *v_cols_ptr;
    const int64_t  *v_vals_ptr;
    const uint32_t *c_row_ptr;
    const uint32_t *c_col_idx;
    const int64_t  *c_values;
    const uint32_t *e_row_ptr;
    const uint32_t *e_col_idx;
    const int64_t  *e_values;
    uint64_t        i32_b_bound;
    uint32_t        stage_id_off[8];
    const uint32_t *stage_row_idx_ptr;
} IncidenceDeviceView;

typedef struct T5PlanInfo {
    uint32_t num_banks;
    uint32_t total_rows;
    uint32_t n_inner;
    uint32_t num_blocks5;
    uint32_t num_planes;
    uint32_t max_a_bits;
    uint32_t offset_bytes;
    uint32_t num_subpanels;
    uint64_t stored_block_codes;
    uint64_t naf_nonzero_trits;
    uint64_t requested_plan_bytes;
    uint64_t compiler_scratch_bytes;
} T5PlanInfo;

typedef struct T5ExecInfo {
    uint32_t accumulator_bits;
    uint32_t table_element_bits;
    uint32_t panel_columns;
    uint32_t offset_bytes;
    uint64_t table_workspace_bytes;
    uint64_t peak_execution_workspace_bytes;
    uint64_t table_additions_per_column;
    uint64_t num_threads_used;
} T5ExecInfo;

typedef struct T5Counters {
    uint64_t general_multiplications;
    uint64_t response_table_additions;
    uint64_t within_plane_additions;
    uint64_t between_plane_additions;
    uint64_t horner_shifts;
    uint64_t sign_negations;
    uint64_t exact_divisions;
    uint64_t total_named_scalar_ops;
    uint64_t table_reads;
    uint64_t naf_nonzero_trits;
    uint64_t stored_block_codes;
} T5Counters;

typedef void (*WorkerChunkFn)(uint32_t task_idx, uint32_t num_tasks, uint8_t *arg);
typedef void (*ParallelForFn)(uint8_t *pool_ctx, uint32_t num_tasks, WorkerChunkFn func, uint8_t *arg);

/* Symbols exported by pure-Rust `#![no_std]` staticlib (`zero_mul_t4_core`) */
extern uint32_t rust_t4_cpu_has_avx2(void);
extern int32_t rust_t4_plan_create_with_pool(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T4Plan **out_plan
);
extern int32_t rust_t4_plan_create_affine_with_pool(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T4Plan **out_plan
);
extern void rust_t4_plan_destroy(T4Plan *plan);
extern int32_t rust_t4_plan_get_info(const T4Plan *plan, T4PlanInfo *out_info);
extern int32_t rust_t4_plan_get_device_view(const T4Plan *plan, T4PlanDeviceView *out_view);
extern int32_t rust_t4_execute_cpu_ex_with_pool(
    const T4Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    uint32_t force_scalar,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T4Counters *counters
);
extern int32_t rust_t4_execute_exact_i576_with_pool(
    const T4Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint64_t *const *bank_acc_i576,
    uint32_t accumulate,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T4Counters *counters
);
extern int32_t rust_t4_i576_add_bf16(
    uint64_t *acc_i576,
    const uint16_t *bf16_words,
    uint64_t count,
    uint32_t accumulate
);
extern int32_t rust_t4_i576_add_inplace(
    uint64_t *dst_i576,
    const uint64_t *src_i576,
    uint64_t count
);
extern int32_t rust_t4_project_i576_to_bf16(
    const uint64_t *acc_i576,
    uint16_t *out_bf16,
    uint64_t count
);

extern int32_t rust_incidence_source_create(uint32_t dimension, IncidenceSource **out_src);
extern int32_t rust_incidence_source_get_view(const IncidenceSource *src, IncidenceSourceView *out_view);
extern void rust_incidence_source_destroy(IncidenceSource *src);
extern int32_t rust_incidence_transform_z_with_pool(
    const IncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *z_out,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    IncidenceCounters *counters
);
extern int32_t rust_incidence_panel_prepare_with_pool(
    const IncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    IncidenceZPanel **out_panel,
    IncidenceCounters *counters
);
extern void rust_incidence_panel_destroy(IncidenceZPanel *panel);
extern int32_t rust_incidence_ktap_plan_from_csr(
    const IncidenceSource *src,
    uint32_t m_rows,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const int64_t *values,
    int64_t denominator,
    IncidenceHybridPlan **out_plan
);
extern int32_t rust_incidence_ktap_plan_compile_blind(
    const IncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    IncidenceHybridPlan **out_plan,
    uint64_t *out_nnz,
    IncidenceCounters *compile_counters
);
extern int32_t rust_incidence_hybrid_plan_from_parts(
    const IncidenceSource *src,
    uint32_t m_rows,
    const int64_t *u_vec,
    const int64_t *v_vec,
    const uint32_t *c_row_ptr,
    const uint32_t *c_col_idx,
    const int64_t *c_values,
    int64_t c_denominator,
    const uint32_t *e_row_ptr,
    const uint32_t *e_col_idx,
    const int64_t *e_values,
    IncidenceHybridPlan **out_plan
);
extern int32_t rust_incidence_hybrid_compile_blind(
    const IncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    uint32_t max_taps_per_row,
    IncidenceHybridPlan **out_plan,
    IncidenceHybridInfo *out_info
);
extern void rust_incidence_plan_destroy(IncidenceHybridPlan *plan);
extern int32_t rust_incidence_plan_get_info(const IncidenceHybridPlan *plan, IncidenceHybridInfo *out_info);
extern int32_t rust_incidence_plan_get_device_view(const IncidenceHybridPlan *plan, IncidenceDeviceView *out_view);
extern int32_t rust_incidence_execute_with_panel_with_pool(
    const IncidenceHybridPlan *plan,
    const IncidenceZPanel *panel,
    const int64_t *b_mat,
    int64_t *out_mat,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    IncidenceCounters *counters
);
extern int32_t rust_incidence_execute_cpu_with_pool(
    const IncidenceHybridPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    IncidenceCounters *counters
);

extern int32_t rust_t5_plan_create(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    int64_t denominator,
    CsdHornerT5RustPlan **out_plan
);
extern void rust_t5_plan_destroy(CsdHornerT5RustPlan *plan);
extern int32_t rust_t5_plan_info(const CsdHornerT5RustPlan *plan, T5PlanInfo *out_info);

typedef struct T5BankDesc {
    uint32_t num_rows;
    uint32_t row_start;
} T5BankDesc;

typedef struct T5RowDesc {
    uint32_t plane_start;
    uint32_t plane_count;
} T5RowDesc;

typedef struct T5PlaneDesc {
    uint32_t entry_start;
    uint32_t entry_count;
    uint32_t positive_count;
    uint8_t  plane;
} T5PlaneDesc;

typedef struct T5DeviceView {
    uint32_t          num_banks;
    uint32_t          total_rows;
    uint32_t          n_inner;
    uint32_t          num_blocks5;
    uint32_t          max_a_bits;
    uint32_t          num_planes;
    uint32_t          num_entries;
    uint32_t          offset_bytes;
    uint32_t          subpanel_blocks;
    uint32_t          num_subpanels;
    int64_t           denominator;
    const T5BankDesc *banks_ptr;
    const T5RowDesc  *rows_ptr;
    const T5PlaneDesc *planes_ptr;
    const uint16_t   *offsets16_ptr;
    const uint32_t   *offsets32_ptr;
    const uint64_t   *offsets64_ptr;
    const uint8_t    *subpanel_positive_ptr;
    const uint8_t    *subpanel_negative_ptr;
    const uint32_t   *subpanel_row_entry_start_ptr;
} T5DeviceView;

extern int32_t rust_t5_plan_get_device_view(const CsdHornerT5RustPlan *plan, T5DeviceView *out_view);
extern int32_t rust_t5_execute_cpu_with_pool(
    const CsdHornerT5RustPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    uint32_t panel_columns,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T5Counters *counters,
    T5ExecInfo *exec_info
);

typedef struct Cb12PlanInfo {
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t num_steps;
    uint32_t unique_nonzero_words;
    uint32_t codebook_entries_used;
    uint32_t tail_nnz;
    uint32_t has_bias;
    uint32_t pad0;
    uint64_t raw_weight_bytes;
    uint64_t packed_stripes_bytes;
    uint64_t total_packed_bytes;
} Cb12PlanInfo;

typedef struct Cb12DeviceView {
    uint32_t        m_rows;
    uint32_t        k_cols;
    uint32_t        num_steps;
    uint32_t        tail_nnz;
    uint32_t        has_bias;
    uint32_t        pad0;
    uint64_t        packed_stripes_len_u32;
    const uint16_t *codebook_u16_ptr;
    const uint32_t *packed_stripes_u32_ptr;
    const uint32_t *tail_row_ptr;
    const uint32_t *tail_col_u32_ptr;
    const uint16_t *tail_val_u16_ptr;
    const uint16_t *bias_u16_ptr;
} Cb12DeviceView;

extern int32_t rust_cb12_plan_create_with_pool(
    uint32_t m_rows,
    uint32_t k_cols,
    const uint16_t *weights_row_major,
    const uint16_t *bias_opt,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    Cb12Plan **out_plan
);
extern void rust_cb12_plan_destroy(Cb12Plan *plan);
extern int32_t rust_cb12_plan_get_info(const Cb12Plan *plan, Cb12PlanInfo *out_info);
extern int32_t rust_cb12_plan_get_device_view(const Cb12Plan *plan, Cb12DeviceView *out_view);
extern int32_t rust_cb12_unpack_cpu(const Cb12Plan *plan, uint16_t *out_weights_bf16);
extern int32_t rust_cb12_gather_rows_cpu(
    const Cb12Plan *plan,
    const int64_t *ids_i64,
    uint32_t num_ids,
    int64_t padding_idx,
    uint16_t *out_bf16
);

typedef struct Cb10PlanInfo {
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t num_steps;
    uint32_t scheme_bits;
    uint32_t codebook_capacity;
    uint32_t stripe_words_per_step;
    uint32_t unique_nonzero_magnitudes;
    uint32_t codebook_entries_used;
    uint32_t tail_nnz;
    uint32_t tail_cols_is_u16;
    uint32_t has_bias;
    uint32_t pad0;
    uint64_t raw_weight_bytes;
    uint64_t packed_stripes_bytes;
    uint64_t tail_bytes;
    uint64_t total_packed_bytes;
} Cb10PlanInfo;

typedef struct Cb10DeviceView {
    uint32_t        m_rows;
    uint32_t        k_cols;
    uint32_t        num_steps;
    uint32_t        scheme_bits;
    uint32_t        codebook_capacity;
    uint32_t        stripe_words_per_step;
    uint32_t        tail_nnz;
    uint32_t        tail_cols_is_u16;
    uint32_t        has_bias;
    uint32_t        pad0;
    uint64_t        packed_stripes_len_u32;
    const uint16_t *mag_codebook_u16_ptr;
    const uint32_t *packed_stripes_u32_ptr;
    const uint32_t *tail_row_ptr;
    const uint16_t *tail_col_u16_ptr;
    const uint32_t *tail_col_u32_ptr;
    const uint16_t *tail_val_u16_ptr;
    const uint16_t *bias_u16_ptr;
} Cb10DeviceView;

extern int32_t rust_cb10_plan_create_with_pool(
    uint32_t m_rows,
    uint32_t k_cols,
    const uint16_t *weights_row_major,
    const uint16_t *bias_opt,
    uint32_t scheme,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    Cb10Plan **out_plan
);
extern void rust_cb10_plan_destroy(Cb10Plan *plan);
extern int32_t rust_cb10_plan_get_info(const Cb10Plan *plan, Cb10PlanInfo *out_info);
extern int32_t rust_cb10_plan_get_device_view(const Cb10Plan *plan, Cb10DeviceView *out_view);
extern int32_t rust_cb10_unpack_cpu(const Cb10Plan *plan, uint16_t *out_weights_bf16);
extern int32_t rust_cb10_gather_rows_cpu(
    const Cb10Plan *plan,
    const int64_t *ids_i64,
    uint32_t num_ids,
    int64_t padding_idx,
    uint16_t *out_bf16
);

typedef struct Odd128PlanInfo {
    uint32_t num_banks;
    uint32_t total_rows;
    uint32_t columns;
    uint32_t block_size;
    uint32_t refs_is_u16;
    uint32_t has_affine_bias;
    uint32_t num_bins;
    uint32_t num_groups;
    uint32_t num_refs;
    uint32_t num_dag_nodes;
    uint32_t min_nonempty_row_extra;
    uint32_t max_nonempty_row_extra;
    uint64_t raw_weight_bytes;
    uint64_t packed_plan_bytes;
    uint64_t allocated_struct_bytes;
    uint64_t dag_reused_references;
    uint64_t total_nonzero_weights;
    uint64_t multi_member_groups;
    uint64_t singleton_groups;
} Odd128PlanInfo;

extern int32_t rust_odd128_plan_create_with_pool(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    Odd128Plan **out_plan
);
extern int32_t rust_odd128_plan_create_affine_with_pool(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    Odd128Plan **out_plan
);
extern int32_t rust_odd128_plan_create_configured_with_pool(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    const uint16_t *const *bank_biases,
    uint32_t block_size,
    uint32_t min_dag_fanout,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    Odd128Plan **out_plan
);
extern void rust_odd128_plan_destroy(Odd128Plan *plan);
extern int32_t rust_odd128_plan_get_info(const Odd128Plan *plan, Odd128PlanInfo *out_info);
extern int32_t rust_odd128_execute_cpu_ex_with_pool(
    const Odd128Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    uint32_t force_scalar,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T4Counters *counters
);
extern int32_t rust_odd128_execute_exact_i576_with_pool(
    const Odd128Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint64_t *const *bank_acc_i576,
    uint32_t accumulate,
    uint32_t num_threads,
    ParallelForFn par_fn,
    uint8_t *pool_ctx,
    T4Counters *counters
);

/* =========================================================================
 * 0. Cross-Platform Synchronization, Memory, File & Dynamic-Loader Helpers
 * ========================================================================= */

#ifdef _WIN32

typedef CRITICAL_SECTION   t4_mutex_t;
typedef CONDITION_VARIABLE t4_cond_t;
typedef HANDLE             t4_thread_t;
typedef HMODULE            t4_dl_t;

static void t4_mutex_init(t4_mutex_t *m)   { InitializeCriticalSection(m); }
static void t4_mutex_lock(t4_mutex_t *m)   { EnterCriticalSection(m); }
static void t4_mutex_unlock(t4_mutex_t *m) { LeaveCriticalSection(m); }

static void t4_cond_init(t4_cond_t *c)                       { InitializeConditionVariable(c); }
static void t4_cond_wait(t4_cond_t *c, t4_mutex_t *m)        { SleepConditionVariableCS(c, m, INFINITE); }
static void t4_cond_signal(t4_cond_t *c)                     { WakeConditionVariable(c); }
static void t4_cond_broadcast(t4_cond_t *c)                  { WakeAllConditionVariable(c); }

static void disable_os_power_throttling_thread_only(void) {
    PROCESS_POWER_THROTTLING_STATE state;
    memset(&state, 0, sizeof(state));
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask = 0u;
    (void)SetThreadInformation(
        GetCurrentThread(),
        ThreadPowerThrottling,
        &state,
        (DWORD)sizeof(state)
    );
}

static void disable_os_power_throttling_current_process_and_thread(void) {
    PROCESS_POWER_THROTTLING_STATE state;
    memset(&state, 0, sizeof(state));
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask = 0u;
    (void)SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
    (void)SetProcessInformation(
        GetCurrentProcess(),
        ProcessPowerThrottling,
        &state,
        (DWORD)sizeof(state)
    );
    (void)SetThreadInformation(
        GetCurrentThread(),
        ThreadPowerThrottling,
        &state,
        (DWORD)sizeof(state)
    );
}

static uint32_t query_logical_cpu_count(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors >= 1u) ? (uint32_t)si.dwNumberOfProcessors : 1u;
}

static uint8_t *t4_page_alloc(size_t nbytes) {
    return (uint8_t *)VirtualAlloc(NULL, nbytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}

static void t4_page_free(uint8_t *ptr) {
    if (ptr) {
        VirtualFree(ptr, 0u, MEM_RELEASE);
    }
}

static t4_dl_t t4_open_cuda_driver(void) {
    return LoadLibraryA("nvcuda.dll");
}

static void *resolve_cu_sym(t4_dl_t dll, const char *v2_name, const char *v1_name) {
    FARPROC p = GetProcAddress(dll, v2_name);
    if (!p && v1_name) {
        p = GetProcAddress(dll, v1_name);
    }
    return (void *)(uintptr_t)p;
}

static FILE *t4_fopen_rb(const char *path) {
    FILE *fp = NULL;
    if (fopen_s(&fp, path, "rb") != 0) {
        return NULL;
    }
    return fp;
}

#else /* POSIX / Linux */

typedef pthread_mutex_t t4_mutex_t;
typedef pthread_cond_t  t4_cond_t;
typedef pthread_t       t4_thread_t;
typedef void           *t4_dl_t;

static void t4_mutex_init(t4_mutex_t *m)   { pthread_mutex_init(m, NULL); }
static void t4_mutex_lock(t4_mutex_t *m)   { pthread_mutex_lock(m); }
static void t4_mutex_unlock(t4_mutex_t *m) { pthread_mutex_unlock(m); }

static void t4_cond_init(t4_cond_t *c)                { pthread_cond_init(c, NULL); }
static void t4_cond_wait(t4_cond_t *c, t4_mutex_t *m) { pthread_cond_wait(c, m); }
static void t4_cond_signal(t4_cond_t *c)              { pthread_cond_signal(c); }
static void t4_cond_broadcast(t4_cond_t *c)           { pthread_cond_broadcast(c); }

static void disable_os_power_throttling_thread_only(void) {}
static void disable_os_power_throttling_current_process_and_thread(void) {}

static uint32_t query_logical_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0L) ? (uint32_t)n : 1u;
}

static uint8_t *t4_page_alloc(size_t nbytes) {
    long pg = sysconf(_SC_PAGESIZE);
    size_t align = (pg > 4096L) ? (size_t)pg : 4096u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, nbytes) != 0 || !ptr) {
        return NULL;
    }
    memset(ptr, 0, nbytes);
    return (uint8_t *)ptr;
}

static void t4_page_free(uint8_t *ptr) {
    free(ptr);
}

static t4_dl_t t4_open_cuda_driver(void) {
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (!h) {
        h = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    }
    return h;
}

static void *resolve_cu_sym(t4_dl_t dll, const char *v2_name, const char *v1_name) {
    void *p = dlsym(dll, v2_name);
    if (!p && v1_name) {
        p = dlsym(dll, v1_name);
    }
    return p;
}

static FILE *t4_fopen_rb(const char *path) {
    return fopen(path, "rb");
}

#endif

static void t4_copy_cstr(char *dst, size_t dst_cap, const char *src) {
    if (!dst || dst_cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t i = 0u;
    while (i + 1u < dst_cap && src[i] != '\0') {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

/* =========================================================================
 * 1. Persistent Multi-Core Worker Pool (Windows & POSIX `pthread`)
 * ========================================================================= */

#define MAX_POOL_WORKERS 64u

typedef struct HostThreadPool {
    uint32_t      num_workers;
    int           shutdown;
    t4_mutex_t    serial_cs;
    t4_mutex_t    state_cs;
    t4_cond_t     cv_work;
    t4_cond_t     cv_done;
    uint64_t      generation;
    uint32_t      num_tasks;
    uint32_t      active_workers;
    WorkerChunkFn func;
    uint8_t      *arg;
    t4_thread_t   threads[MAX_POOL_WORKERS];
} HostThreadPool;

typedef struct WorkerStartArg {
    HostThreadPool *pool;
    uint32_t        worker_id;
} WorkerStartArg;

static HostThreadPool g_pool;

static void pool_worker_loop(HostThreadPool *pool, uint32_t worker_id) {
    disable_os_power_throttling_thread_only();

    uint64_t seen_gen = 0ULL;
    for (;;) {
        t4_mutex_lock(&pool->state_cs);
        while (pool->generation == seen_gen && !pool->shutdown) {
            t4_cond_wait(&pool->cv_work, &pool->state_cs);
        }
        if (pool->shutdown) {
            t4_mutex_unlock(&pool->state_cs);
            return;
        }
        seen_gen = pool->generation;
        uint32_t ntasks = pool->num_tasks;
        WorkerChunkFn fn = pool->func;
        uint8_t *arg = pool->arg;
        t4_mutex_unlock(&pool->state_cs);

        if (worker_id < ntasks) {
            fn(worker_id, ntasks, arg);
            t4_mutex_lock(&pool->state_cs);
            pool->active_workers--;
            if (pool->active_workers == 0u) {
                t4_cond_signal(&pool->cv_done);
            }
            t4_mutex_unlock(&pool->state_cs);
        }
    }
}

#ifdef _WIN32
static INIT_ONCE g_pool_once = INIT_ONCE_STATIC_INIT;

static unsigned __stdcall pool_worker_entry(void *raw_arg) {
    WorkerStartArg *sa = (WorkerStartArg *)raw_arg;
    HostThreadPool *pool = sa->pool;
    uint32_t worker_id = sa->worker_id;
    free(sa);
    pool_worker_loop(pool, worker_id);
    return 0u;
}
#else
static pthread_once_t g_pool_once = PTHREAD_ONCE_INIT;

static void *pool_worker_entry(void *raw_arg) {
    WorkerStartArg *sa = (WorkerStartArg *)raw_arg;
    HostThreadPool *pool = sa->pool;
    uint32_t worker_id = sa->worker_id;
    free(sa);
    pool_worker_loop(pool, worker_id);
    return NULL;
}
#endif

static void init_pool_impl(void) {
    disable_os_power_throttling_current_process_and_thread();

    uint32_t nw = query_logical_cpu_count();
    if (nw < 1u) nw = 1u;
    if (nw > MAX_POOL_WORKERS) nw = MAX_POOL_WORKERS;

    memset(&g_pool, 0, sizeof(g_pool));
    g_pool.num_workers = nw;
    t4_mutex_init(&g_pool.serial_cs);
    t4_mutex_init(&g_pool.state_cs);
    t4_cond_init(&g_pool.cv_work);
    t4_cond_init(&g_pool.cv_done);

    for (uint32_t wid = 1u; wid < nw; wid++) {
        WorkerStartArg *sa = (WorkerStartArg *)malloc(sizeof(WorkerStartArg));
        if (!sa) {
            g_pool.num_workers = wid;
            break;
        }
        sa->pool = &g_pool;
        sa->worker_id = wid;
#ifdef _WIN32
        uintptr_t th = _beginthreadex(NULL, 0, pool_worker_entry, sa, 0, NULL);
        if (th == 0) {
            free(sa);
            g_pool.num_workers = wid;
            break;
        }
        g_pool.threads[wid] = (HANDLE)th;
#else
        if (pthread_create(&g_pool.threads[wid], NULL, pool_worker_entry, sa) != 0) {
            free(sa);
            g_pool.num_workers = wid;
            break;
        }
        pthread_detach(g_pool.threads[wid]);
#endif
    }
}

#ifdef _WIN32
static BOOL CALLBACK init_pool_once_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    init_pool_impl();
    return TRUE;
}
static HostThreadPool *get_host_pool(void) {
    InitOnceExecuteOnce(&g_pool_once, init_pool_once_cb, NULL, NULL);
    return &g_pool;
}
#else
static HostThreadPool *get_host_pool(void) {
    pthread_once(&g_pool_once, init_pool_impl);
    return &g_pool;
}
#endif

static void host_parallel_for_cb(uint8_t *pool_ctx, uint32_t num_tasks, WorkerChunkFn func, uint8_t *arg) {
    HostThreadPool *pool = (HostThreadPool *)pool_ctx;
    uint32_t tasks = (num_tasks > pool->num_workers) ? pool->num_workers : num_tasks;
    if (tasks <= 1u) {
        func(0u, 1u, arg);
        return;
    }
    t4_mutex_lock(&pool->serial_cs);

    t4_mutex_lock(&pool->state_cs);
    pool->generation++;
    pool->num_tasks = tasks;
    pool->func = func;
    pool->arg = arg;
    pool->active_workers = tasks - 1u;
    t4_cond_broadcast(&pool->cv_work);
    t4_mutex_unlock(&pool->state_cs);

    func(0u, tasks, arg);

    t4_mutex_lock(&pool->state_cs);
    while (pool->active_workers > 0u) {
        t4_cond_wait(&pool->cv_done, &pool->state_cs);
    }
    t4_mutex_unlock(&pool->state_cs);

    t4_mutex_unlock(&pool->serial_cs);
}

/* ---------------- Public CPU C-ABI Exports ---------------- */

T4_API void t4_disable_os_power_throttling(void) {
    disable_os_power_throttling_current_process_and_thread();
    (void)get_host_pool();
}

T4_API uint32_t t4_default_threads(void) {
    return get_host_pool()->num_workers;
}

T4_API uint32_t t4_cpu_has_avx2(void) {
    return rust_t4_cpu_has_avx2();
}

T4_API int32_t t4_plan_create(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_threads,
    T4Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_t4_plan_create_with_pool(
        num_banks, bank_rows, columns, bank_weights,
        nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API int32_t t4_plan_create_affine(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    T4Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_t4_plan_create_affine_with_pool(
        num_banks, bank_rows, columns, bank_weights, bank_biases,
        nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API void t4_plan_destroy(T4Plan *plan) {
    rust_t4_plan_destroy(plan);
}

T4_API int32_t t4_plan_get_info(const T4Plan *plan, T4PlanInfo *out_info) {
    return rust_t4_plan_get_info(plan, out_info);
}

T4_API int32_t t4_execute_cpu_ex(
    const T4Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    uint32_t force_scalar,
    T4Counters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_t4_execute_cpu_ex_with_pool(
        plan, num_drives, drives_row_major, bank_outputs, bank_biases,
        nt, force_scalar, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

T4_API int32_t t4_execute_cpu(
    const T4Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    uint32_t num_threads,
    T4Counters *counters
) {
    return t4_execute_cpu_ex(
        plan, num_drives, drives_row_major, bank_outputs, NULL, num_threads, 0u, counters
    );
}

T4_API int32_t t4_execute_exact_i576(
    const T4Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint64_t *const *bank_acc_i576,
    uint32_t accumulate,
    uint32_t num_threads,
    T4Counters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_t4_execute_exact_i576_with_pool(
        plan, num_drives, drives_row_major, bank_acc_i576, accumulate,
        nt, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

T4_API int32_t t4_i576_add_bf16_tensor(
    uint64_t *acc_i576,
    const uint16_t *bf16_words,
    uint64_t count,
    uint32_t accumulate
) {
    return rust_t4_i576_add_bf16(acc_i576, bf16_words, count, accumulate);
}

T4_API int32_t t4_i576_add_inplace(
    uint64_t *dst_i576,
    const uint64_t *src_i576,
    uint64_t count
) {
    return rust_t4_i576_add_inplace(dst_i576, src_i576, count);
}

T4_API int32_t t4_project_i576_to_bf16(
    const uint64_t *acc_i576,
    uint16_t *out_bf16,
    uint64_t count
) {
    return rust_t4_project_i576_to_bf16(acc_i576, out_bf16, count);
}

/* ---------------- Public CPU C-ABI Exports: Engine I (Pruned Radix-5 Incidence & 4-Term Hybrid) ---------------- */

T4_API int32_t t4_incidence_source_create(uint32_t dimension, IncidenceSource **out_src) {
    return rust_incidence_source_create(dimension, out_src);
}

T4_API void t4_incidence_source_destroy(IncidenceSource *src) {
    rust_incidence_source_destroy(src);
}

T4_API uint64_t t4_incidence_source_adds_per_vec(const IncidenceSource *src) {
    if (!src) return 0ULL;
    IncidenceSourceView sv;
    if (rust_incidence_source_get_view(src, &sv) != T4_OK) return 0ULL;
    return sv.response_adds_per_vec;
}

T4_API int32_t t4_incidence_transform_z(
    const IncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *z_out,
    uint32_t num_threads,
    IncidenceCounters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_incidence_transform_z_with_pool(
        src, p_cols, b_mat, z_out, nt, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

T4_API int32_t t4_incidence_panel_prepare(
    const IncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    uint32_t num_threads,
    IncidenceZPanel **out_panel,
    IncidenceCounters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_incidence_panel_prepare_with_pool(
        src, p_cols, b_mat, nt, host_parallel_for_cb, (uint8_t *)pool, out_panel, counters
    );
}

T4_API void t4_incidence_panel_destroy(IncidenceZPanel *panel) {
    rust_incidence_panel_destroy(panel);
}

T4_API int32_t t4_incidence_ktap_plan_from_csr(
    const IncidenceSource *src,
    uint32_t m_rows,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const int64_t *values,
    int64_t denominator,
    IncidenceHybridPlan **out_plan
) {
    return rust_incidence_ktap_plan_from_csr(src, m_rows, row_ptr, col_idx, values, denominator, out_plan);
}

T4_API int32_t t4_incidence_ktap_plan_compile_blind(
    const IncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    IncidenceHybridPlan **out_plan,
    uint64_t *out_nnz,
    IncidenceCounters *compile_counters
) {
    return rust_incidence_ktap_plan_compile_blind(src, m_rows, a_raw, out_plan, out_nnz, compile_counters);
}

T4_API int32_t t4_incidence_hybrid_plan_from_parts(
    const IncidenceSource *src,
    uint32_t m_rows,
    const int64_t *u_vec,
    const int64_t *v_vec,
    const uint32_t *c_row_ptr,
    const uint32_t *c_col_idx,
    const int64_t *c_values,
    int64_t c_denominator,
    const uint32_t *e_row_ptr,
    const uint32_t *e_col_idx,
    const int64_t *e_values,
    IncidenceHybridPlan **out_plan
) {
    return rust_incidence_hybrid_plan_from_parts(
        src, m_rows, u_vec, v_vec, c_row_ptr, c_col_idx, c_values, c_denominator,
        e_row_ptr, e_col_idx, e_values, out_plan
    );
}

T4_API int32_t t4_incidence_hybrid_compile_blind(
    const IncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    uint32_t max_taps_per_row,
    IncidenceHybridPlan **out_plan,
    IncidenceHybridInfo *out_info
) {
    return rust_incidence_hybrid_compile_blind(src, m_rows, a_raw, max_taps_per_row, out_plan, out_info);
}

T4_API void t4_incidence_plan_destroy(IncidenceHybridPlan *plan) {
    rust_incidence_plan_destroy(plan);
}

T4_API int32_t t4_incidence_plan_get_info(const IncidenceHybridPlan *plan, IncidenceHybridInfo *out_info) {
    return rust_incidence_plan_get_info(plan, out_info);
}

T4_API int32_t t4_incidence_execute_with_panel(
    const IncidenceHybridPlan *plan,
    const IncidenceZPanel *panel,
    const int64_t *b_mat,
    int64_t *out_mat,
    uint32_t num_threads,
    IncidenceCounters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_incidence_execute_with_panel_with_pool(
        plan, panel, b_mat, out_mat, nt, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

T4_API int32_t t4_incidence_execute_cpu(
    const IncidenceHybridPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    uint32_t num_threads,
    IncidenceCounters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_incidence_execute_cpu_with_pool(
        plan, p_cols, b_mat, out_mat, nt, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

/* ---------------- Public CPU C-ABI Exports: Engine II Integer (Compact v3 K64 CSD-Horner-T5) ---------------- */

T4_API int32_t t4_t5_plan_create(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    int64_t denominator,
    CsdHornerT5RustPlan **out_plan
) {
    return rust_t5_plan_create(num_banks, bank_rows, n_inner, bank_a_mats, denominator, out_plan);
}

T4_API void t4_t5_plan_destroy(CsdHornerT5RustPlan *plan) {
    rust_t5_plan_destroy(plan);
}

T4_API int32_t t4_t5_plan_info(const CsdHornerT5RustPlan *plan, T5PlanInfo *out_info) {
    return rust_t5_plan_info(plan, out_info);
}

T4_API int32_t t4_t5_execute_cpu(
    const CsdHornerT5RustPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    uint32_t panel_columns,
    uint32_t num_threads,
    T5Counters *counters,
    T5ExecInfo *exec_info
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_t5_execute_cpu_with_pool(
        plan, p_cols, b_mat, bank_out_mats, panel_columns,
        nt, host_parallel_for_cb, (uint8_t *)pool, counters, exec_info
    );
}

/* ---------------- Public CPU C-ABI Exports: Lossless 12-Bit .shared-SRAM BF16 Codebook ---------------- */

T4_API int32_t t4_cb12_plan_create(
    uint32_t m_rows,
    uint32_t k_cols,
    const uint16_t *weights_row_major,
    const uint16_t *bias_opt,
    uint32_t num_threads,
    Cb12Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_cb12_plan_create_with_pool(
        m_rows, k_cols, weights_row_major, bias_opt,
        nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API void t4_cb12_plan_destroy(Cb12Plan *plan) {
    rust_cb12_plan_destroy(plan);
}

T4_API int32_t t4_cb12_plan_get_info(const Cb12Plan *plan, Cb12PlanInfo *out_info) {
    return rust_cb12_plan_get_info(plan, out_info);
}

T4_API int32_t t4_cb12_unpack_cpu(const Cb12Plan *plan, uint16_t *out_weights_bf16) {
    return rust_cb12_unpack_cpu(plan, out_weights_bf16);
}

T4_API int32_t t4_cb12_gather_rows_cpu(
    const Cb12Plan *plan,
    const int64_t *ids_i64,
    uint32_t num_ids,
    int64_t padding_idx,
    uint16_t *out_bf16
) {
    return rust_cb12_gather_rows_cpu(plan, ids_i64, num_ids, padding_idx, out_bf16);
}

/* ---------------- Public CPU C-ABI Exports: Sign-Split cb10/cb11 .shared-SRAM BF16 Codebook ---------------- */

T4_API int32_t t4_cb10_plan_create(
    uint32_t m_rows,
    uint32_t k_cols,
    const uint16_t *weights_row_major,
    const uint16_t *bias_opt,
    uint32_t scheme,
    uint32_t num_threads,
    Cb10Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_cb10_plan_create_with_pool(
        m_rows, k_cols, weights_row_major, bias_opt, scheme,
        nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API void t4_cb10_plan_destroy(Cb10Plan *plan) {
    rust_cb10_plan_destroy(plan);
}

T4_API int32_t t4_cb10_plan_get_info(const Cb10Plan *plan, Cb10PlanInfo *out_info) {
    return rust_cb10_plan_get_info(plan, out_info);
}

T4_API int32_t t4_cb10_unpack_cpu(const Cb10Plan *plan, uint16_t *out_weights_bf16) {
    return rust_cb10_unpack_cpu(plan, out_weights_bf16);
}

T4_API int32_t t4_cb10_gather_rows_cpu(
    const Cb10Plan *plan,
    const int64_t *ids_i64,
    uint32_t num_ids,
    int64_t padding_idx,
    uint16_t *out_bf16
) {
    return rust_cb10_gather_rows_cpu(plan, ids_i64, num_ids, padding_idx, out_bf16);
}

/* ---------------- Public CPU C-ABI Exports: Mode-0 Odd128 Zero-Multiplier BF16 Engine ---------------- */

T4_API int32_t t4_odd128_plan_create(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_threads,
    Odd128Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_odd128_plan_create_with_pool(
        num_banks, bank_rows, columns, bank_weights,
        nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API int32_t t4_odd128_plan_create_affine(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    Odd128Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_odd128_plan_create_affine_with_pool(
        num_banks, bank_rows, columns, bank_weights, bank_biases,
        nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API int32_t t4_odd128_plan_create_configured(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    const uint16_t *const *bank_biases,
    uint32_t block_size,
    uint32_t min_dag_fanout,
    uint32_t num_threads,
    Odd128Plan **out_plan
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_odd128_plan_create_configured_with_pool(
        num_banks, bank_rows, columns, bank_weights, bank_biases,
        block_size, min_dag_fanout, nt, host_parallel_for_cb, (uint8_t *)pool, out_plan
    );
}

T4_API void t4_odd128_plan_destroy(Odd128Plan *plan) {
    rust_odd128_plan_destroy(plan);
}

T4_API int32_t t4_odd128_plan_get_info(const Odd128Plan *plan, Odd128PlanInfo *out_info) {
    return rust_odd128_plan_get_info(plan, out_info);
}

T4_API int32_t t4_odd128_execute_cpu_ex(
    const Odd128Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    const uint16_t *const *bank_biases,
    uint32_t num_threads,
    uint32_t force_scalar,
    T4Counters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_odd128_execute_cpu_ex_with_pool(
        plan, num_drives, drives_row_major, bank_outputs, bank_biases,
        nt, force_scalar, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

T4_API int32_t t4_odd128_execute_cpu(
    const Odd128Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    uint32_t num_threads,
    T4Counters *counters
) {
    return t4_odd128_execute_cpu_ex(
        plan, num_drives, drives_row_major, bank_outputs, NULL, num_threads, 0u, counters
    );
}

T4_API int32_t t4_odd128_execute_exact_i576(
    const Odd128Plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint64_t *const *bank_acc_i576,
    uint32_t accumulate,
    uint32_t num_threads,
    T4Counters *counters
) {
    HostThreadPool *pool = get_host_pool();
    uint32_t nt = (num_threads == 0u) ? pool->num_workers : num_threads;
    return rust_odd128_execute_exact_i576_with_pool(
        plan, num_drives, drives_row_major, bank_acc_i576, accumulate,
        nt, host_parallel_for_cb, (uint8_t *)pool, counters
    );
}

/* =========================================================================
 * 2. Dynamic CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) PTX Launcher
 * ========================================================================= */

typedef int      CUresult;
typedef int      CUdevice;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef void    *CUevent;
typedef uint64_t CUdeviceptr;

typedef CUresult (CUDA_CB *pfn_cuInit)(unsigned int);
typedef CUresult (CUDA_CB *pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (CUDA_CB *pfn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (CUDA_CB *pfn_cuCtxGetCurrent)(CUcontext *);
typedef CUresult (CUDA_CB *pfn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (CUDA_CB *pfn_cuCtxGetDevice)(CUdevice *);
typedef CUresult (CUDA_CB *pfn_cuCtxSynchronize)(void);
typedef CUresult (CUDA_CB *pfn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (CUDA_CB *pfn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (CUDA_CB *pfn_cuModuleUnload)(CUmodule);
typedef CUresult (CUDA_CB *pfn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (CUDA_CB *pfn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (CUDA_CB *pfn_cuMemFree)(CUdeviceptr);
typedef CUresult (CUDA_CB *pfn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (CUDA_CB *pfn_cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
typedef CUresult (CUDA_CB *pfn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (CUDA_CB *pfn_cuMemHostRegister)(void *, size_t, unsigned int);
typedef CUresult (CUDA_CB *pfn_cuMemHostUnregister)(void *);
typedef CUresult (CUDA_CB *pfn_cuLaunchKernel)(
    CUfunction,
    unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void **, void **
);
typedef CUresult (CUDA_CB *pfn_cuStreamSynchronize)(CUstream);
typedef CUresult (CUDA_CB *pfn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (CUDA_CB *pfn_cuEventDestroy)(CUevent);
typedef CUresult (CUDA_CB *pfn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (CUDA_CB *pfn_cuStreamWaitEvent)(CUstream, CUevent, unsigned int);

typedef struct CudaRuntime {
    int                       loaded;
    int                       module_ready;
    CUresult                  last_err;
    t4_dl_t                   dll;
    CUcontext                 primary_ctx;
    CUcontext                 module_ctx;
    char                      last_ptx_path[1024];
    CUmodule                  module;
    CUfunction                fn_scan_drives;
    CUfunction                fn_build_table;
    CUfunction                fn_fold_coop8_1drive;
    CUfunction                fn_fold_panel;
    CUfunction                fn_fold_full576_fallback;
    CUfunction                fn_int8_pack_a;
    CUfunction                fn_int8_pack_a_strided;
    CUfunction                fn_int8_acquire_b;
    CUfunction                fn_int8_read_tiled;
    CUfunction                fn_int8_direct_imul;
    CUfunction                fn_int8_accum_i64;
    CUfunction                fn_inc_max_abs;
    CUfunction                fn_inc_z_d1;
    CUfunction                fn_inc_stage0;
    CUfunction                fn_inc_stage;
    CUfunction                fn_inc_final_z;
    CUfunction                fn_inc_col_vdot;
    CUfunction                fn_inc_ktap_gather;
    CUfunction                fn_inc_hybrid_gather;
    CUfunction                fn_inc_pp_s0_i32;
    CUfunction                fn_inc_pp_stg_i32;
    CUfunction                fn_inc_pp_fin_i32;
    CUfunction                fn_inc_pp_s0_i64;
    CUfunction                fn_inc_pp_stg_i64;
    CUfunction                fn_inc_pp_fin_i64;
    CUfunction                fn_inc_ktap_gather_strided;
    CUfunction                fn_inc_hybrid_gather_strided;
    int                       has_proj_prefix_ptx;
    CUfunction                fn_cb12_gemv;
    CUfunction                fn_cb12_unpack;
    CUfunction                fn_cb10_gemv;
    CUfunction                fn_cb10_gated_mlp_gemv;
    CUfunction                fn_cb12_gated_mlp_gemv;
    CUfunction                fn_cb10_unpack;
    CUfunction                fn_cb10_tiled_gemm_sm70;
    CUfunction                fn_cb12_tiled_gemm_sm70;
    CUfunction                fn_cb12_gather_rows;
    CUfunction                fn_cb10_gather_rows;
    CUfunction                fn_bccb_2d_fused_bf16;
    CUfunction                fn_bccb_2d_fused_f32;
    CUfunction                fn_i576_check_finite;
    CUfunction                fn_i576_add_bf16;
    CUfunction                fn_i576_add_inplace;
    CUfunction                fn_i576_project_bf16;
    CUfunction                fn_t4_fold_to_i576;
    CUfunction                fn_t4_fold_full576_to_i576_fb;
    CUfunction                fn_t5_k64_build_table;
    CUfunction                fn_t5_k64_fold;
    int                       cc_major;
    int                       has_sm80_mma;
    CUmodule                  module_sm80;
    CUfunction                fn_cb10_mma_gemm_sm80;
    CUfunction                fn_cb12_mma_gemm_sm80;
    CUfunction                fn_cb10_gated_mlp_mma_sm80;
    CUfunction                fn_cb12_gated_mlp_mma_sm80;
    t4_mutex_t                ws_cs;
    CUdeviceptr               ws_s_min;
    CUdeviceptr               ws_mag_bits;
    CUdeviceptr               ws_flags;
    CUdeviceptr               ws_t4_panel;
    size_t                    ws_t4_panel_bytes;
    CUdeviceptr               ws_stage_buf;
    size_t                    ws_stage_bytes;
    CUdeviceptr               ws_inc_max_buf;
    CUdeviceptr               ws_inc_buf;
    size_t                    ws_inc_bytes;
    CUdeviceptr               ws_t5_table;
    size_t                    ws_t5_table_bytes;
    CUevent                   ws_done_event;
    int                       ws_has_last_stream;
    int                       ws_event_recorded;
    CUstream                  ws_last_stream;

    pfn_cuInit                     cuInit;
    pfn_cuDeviceGet                cuDeviceGet;
    pfn_cuDeviceGetAttribute       cuDeviceGetAttribute;
    pfn_cuCtxGetCurrent            cuCtxGetCurrent;
    pfn_cuCtxSetCurrent            cuCtxSetCurrent;
    pfn_cuCtxGetDevice             cuCtxGetDevice;
    pfn_cuCtxSynchronize           cuCtxSynchronize;
    pfn_cuDevicePrimaryCtxRetain   cuDevicePrimaryCtxRetain;
    pfn_cuModuleLoadData           cuModuleLoadData;
    pfn_cuModuleUnload             cuModuleUnload;
    pfn_cuModuleGetFunction        cuModuleGetFunction;
    pfn_cuMemAlloc                 cuMemAlloc;
    pfn_cuMemFree                  cuMemFree;
    pfn_cuMemcpyHtoD               cuMemcpyHtoD;
    pfn_cuMemcpyHtoDAsync          cuMemcpyHtoDAsync;
    pfn_cuMemcpyDtoH               cuMemcpyDtoH;
    pfn_cuMemHostRegister          cuMemHostRegister;
    pfn_cuMemHostUnregister        cuMemHostUnregister;
    pfn_cuLaunchKernel             cuLaunchKernel;
    pfn_cuStreamSynchronize        cuStreamSynchronize;
    pfn_cuEventCreate              cuEventCreate;
    pfn_cuEventDestroy             cuEventDestroy;
    pfn_cuEventRecord              cuEventRecord;
    pfn_cuStreamWaitEvent          cuStreamWaitEvent;
} CudaRuntime;

static CudaRuntime g_cuda;

static void init_cuda_cs_impl(void) {
    memset(&g_cuda, 0, sizeof(g_cuda));
    t4_mutex_init(&g_cuda.ws_cs);
}

#ifdef _WIN32
static INIT_ONCE g_cuda_cs_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK init_cuda_cs_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    init_cuda_cs_impl();
    return TRUE;
}
static void ensure_cuda_mutex_once(void) {
    InitOnceExecuteOnce(&g_cuda_cs_once, init_cuda_cs_cb, NULL, NULL);
}
#else
static pthread_once_t g_cuda_cs_once = PTHREAD_ONCE_INIT;
static void ensure_cuda_mutex_once(void) {
    pthread_once(&g_cuda_cs_once, init_cuda_cs_impl);
}
#endif

#define BIND_CU_FN(dst, dll_handle, v2, v1) do { \
    void *_sym = resolve_cu_sym((dll_handle), (v2), (v1)); \
    memcpy(&(dst), &_sym, sizeof(_sym)); \
} while (0)

static void t4_gpu_cb_stream_release_ring_locked(void);

static void derive_sibling_ptx_path(
    const char *base_ptx_path,
    const char *sibling_filename,
    char *out_buf,
    size_t out_cap
) {
    if (!out_buf || out_cap == 0u) return;
    out_buf[0] = '\0';
    if (!base_ptx_path || !sibling_filename) return;
    const char *last_fwd = strrchr(base_ptx_path, '/');
    const char *last_bwd = strrchr(base_ptx_path, '\\');
    const char *sep = last_fwd;
    if (last_bwd && (!sep || last_bwd > sep)) {
        sep = last_bwd;
    }
    size_t dir_len = sep ? (size_t)((sep - base_ptx_path) + 1) : 0u;
    size_t fn_len = strlen(sibling_filename);
    if (dir_len + fn_len + 1u > out_cap) return;
    if (dir_len > 0u) {
        memcpy(out_buf, base_ptx_path, dir_len);
    }
    memcpy(out_buf + dir_len, sibling_filename, fn_len + 1u);
}

static int ensure_cuda_driver_loaded_locked(void) {
    if (g_cuda.loaded) {
        return T4_OK;
    }
    t4_dl_t h = t4_open_cuda_driver();
    if (!h) {
        g_cuda.last_err = -100;
        return T4_ERR_CUDA;
    }
    g_cuda.dll = h;
    BIND_CU_FN(g_cuda.cuInit, h, "cuInit", NULL);
    BIND_CU_FN(g_cuda.cuDeviceGet, h, "cuDeviceGet", NULL);
    BIND_CU_FN(g_cuda.cuDeviceGetAttribute, h, "cuDeviceGetAttribute", NULL);
    BIND_CU_FN(g_cuda.cuCtxGetCurrent, h, "cuCtxGetCurrent", NULL);
    BIND_CU_FN(g_cuda.cuCtxSetCurrent, h, "cuCtxSetCurrent", NULL);
    BIND_CU_FN(g_cuda.cuCtxGetDevice, h, "cuCtxGetDevice", NULL);
    BIND_CU_FN(g_cuda.cuCtxSynchronize, h, "cuCtxSynchronize", NULL);
    BIND_CU_FN(g_cuda.cuDevicePrimaryCtxRetain, h, "cuDevicePrimaryCtxRetain", NULL);
    BIND_CU_FN(g_cuda.cuModuleLoadData, h, "cuModuleLoadData", NULL);
    BIND_CU_FN(g_cuda.cuModuleUnload, h, "cuModuleUnload", NULL);
    BIND_CU_FN(g_cuda.cuModuleGetFunction, h, "cuModuleGetFunction", NULL);
    BIND_CU_FN(g_cuda.cuMemAlloc, h, "cuMemAlloc_v2", "cuMemAlloc");
    BIND_CU_FN(g_cuda.cuMemFree, h, "cuMemFree_v2", "cuMemFree");
    BIND_CU_FN(g_cuda.cuMemcpyHtoD, h, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    BIND_CU_FN(g_cuda.cuMemcpyHtoDAsync, h, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
    BIND_CU_FN(g_cuda.cuMemcpyDtoH, h, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
    BIND_CU_FN(g_cuda.cuMemHostRegister, h, "cuMemHostRegister_v2", "cuMemHostRegister");
    BIND_CU_FN(g_cuda.cuMemHostUnregister, h, "cuMemHostUnregister", NULL);
    BIND_CU_FN(g_cuda.cuLaunchKernel, h, "cuLaunchKernel", NULL);
    BIND_CU_FN(g_cuda.cuStreamSynchronize, h, "cuStreamSynchronize", NULL);
    BIND_CU_FN(g_cuda.cuEventCreate, h, "cuEventCreate", NULL);
    BIND_CU_FN(g_cuda.cuEventDestroy, h, "cuEventDestroy_v2", "cuEventDestroy");
    BIND_CU_FN(g_cuda.cuEventRecord, h, "cuEventRecord", NULL);
    BIND_CU_FN(g_cuda.cuStreamWaitEvent, h, "cuStreamWaitEvent", NULL);

    if (!g_cuda.cuInit || !g_cuda.cuDeviceGet || !g_cuda.cuCtxGetCurrent ||
        !g_cuda.cuCtxSetCurrent || !g_cuda.cuDevicePrimaryCtxRetain ||
        !g_cuda.cuModuleLoadData || !g_cuda.cuModuleGetFunction ||
        !g_cuda.cuMemAlloc || !g_cuda.cuMemFree || !g_cuda.cuMemcpyHtoD ||
        !g_cuda.cuMemcpyDtoH || !g_cuda.cuLaunchKernel || !g_cuda.cuStreamSynchronize) {
        g_cuda.last_err = -101;
        return T4_ERR_CUDA;
    }
    CUresult cr = g_cuda.cuInit(0u);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    g_cuda.loaded = 1;
    return T4_OK;
}

static void sync_last_stream_or_ctx_locked(void) {
    if (!g_cuda.ws_has_last_stream) return;
    if (g_cuda.cuStreamSynchronize && g_cuda.cuStreamSynchronize(g_cuda.ws_last_stream) == 0) {
        return;
    }
    if (g_cuda.cuCtxSynchronize) {
        (void)g_cuda.cuCtxSynchronize();
    }
}

static int ensure_cuda_context_and_ptx(const char *ptx_path) {
    ensure_cuda_mutex_once();

    int drv_rc = ensure_cuda_driver_loaded_locked();
    if (drv_rc != T4_OK) {
        return drv_rc;
    }

    CUcontext cur = NULL;
    CUresult cr = g_cuda.cuCtxGetCurrent(&cur);
    if (cr != 0 || cur == NULL) {
        if (g_cuda.module_ctx) {
            cur = g_cuda.module_ctx;
        } else {
            if (!g_cuda.primary_ctx) {
                CUdevice dev = 0;
                cr = g_cuda.cuDeviceGet(&dev, 0);
                if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
                cr = g_cuda.cuDevicePrimaryCtxRetain(&g_cuda.primary_ctx, dev);
                if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
            }
            cur = g_cuda.primary_ctx;
        }
        cr = g_cuda.cuCtxSetCurrent(cur);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
    }

    if (ptx_path && ptx_path[0] != '\0') {
        t4_copy_cstr(g_cuda.last_ptx_path, sizeof(g_cuda.last_ptx_path), ptx_path);
    }

    /* If caller switched to a different CUDA context/device, tear down old context's workspace & module
     * cleanly before loading into `cur`. */
    if (g_cuda.module_ready && g_cuda.module_ctx != NULL && cur != g_cuda.module_ctx) {
        t4_gpu_cb_stream_release_ring_locked();
        if (g_cuda.cuCtxSetCurrent(g_cuda.module_ctx) == 0) {
            sync_last_stream_or_ctx_locked();
            if (g_cuda.ws_done_event && g_cuda.cuEventDestroy) {
                g_cuda.cuEventDestroy(g_cuda.ws_done_event);
            }
            if (g_cuda.ws_s_min)       g_cuda.cuMemFree(g_cuda.ws_s_min);
            if (g_cuda.ws_mag_bits)    g_cuda.cuMemFree(g_cuda.ws_mag_bits);
            if (g_cuda.ws_flags)       g_cuda.cuMemFree(g_cuda.ws_flags);
            if (g_cuda.ws_t4_panel)    g_cuda.cuMemFree(g_cuda.ws_t4_panel);
            if (g_cuda.ws_stage_buf)   g_cuda.cuMemFree(g_cuda.ws_stage_buf);
            if (g_cuda.ws_inc_max_buf) g_cuda.cuMemFree(g_cuda.ws_inc_max_buf);
            if (g_cuda.ws_inc_buf)     g_cuda.cuMemFree(g_cuda.ws_inc_buf);
            if (g_cuda.ws_t5_table)    g_cuda.cuMemFree(g_cuda.ws_t5_table);
            if (g_cuda.module_sm80 && g_cuda.cuModuleUnload) {
                g_cuda.cuModuleUnload(g_cuda.module_sm80);
            }
            if (g_cuda.module && g_cuda.cuModuleUnload) {
                g_cuda.cuModuleUnload(g_cuda.module);
            }
        }
        g_cuda.ws_s_min = 0ULL;
        g_cuda.ws_mag_bits = 0ULL;
        g_cuda.ws_flags = 0ULL;
        g_cuda.ws_t4_panel = 0ULL;
        g_cuda.ws_t4_panel_bytes = 0u;
        g_cuda.ws_stage_buf = 0ULL;
        g_cuda.ws_stage_bytes = 0u;
        g_cuda.ws_inc_max_buf = 0ULL;
        g_cuda.ws_inc_buf = 0ULL;
        g_cuda.ws_inc_bytes = 0u;
        g_cuda.ws_t5_table = 0ULL;
        g_cuda.ws_t5_table_bytes = 0u;
        g_cuda.ws_done_event = NULL;
        g_cuda.ws_has_last_stream = 0;
        g_cuda.ws_event_recorded = 0;
        g_cuda.ws_last_stream = NULL;
        g_cuda.module_sm80 = NULL;
        g_cuda.has_sm80_mma = 0;
        g_cuda.has_proj_prefix_ptx = 0;
        g_cuda.cc_major = 0;
        g_cuda.module = NULL;
        g_cuda.module_ctx = NULL;
        g_cuda.module_ready = 0;
        cr = g_cuda.cuCtxSetCurrent(cur);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
    }

    if (!g_cuda.module_ready) {
        const char *eff_ptx = (ptx_path && ptx_path[0] != '\0') ? ptx_path : g_cuda.last_ptx_path;
        if (!eff_ptx || eff_ptx[0] == '\0') {
            g_cuda.last_err = -102;
            return T4_ERR_BAD_ARGUMENT;
        }
        FILE *fp = t4_fopen_rb(eff_ptx);
        if (!fp) {
            g_cuda.last_err = -103;
            return T4_ERR_BAD_ARGUMENT;
        }
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return T4_ERR_CUDA; }
        long sz = ftell(fp);
        if (sz <= 0) { fclose(fp); return T4_ERR_CUDA; }
        rewind(fp);
        char *ptx_buf = (char *)malloc((size_t)sz + 1u);
        if (!ptx_buf) { fclose(fp); return T4_ERR_ALLOCATION_FAILED; }
        size_t rd = fread(ptx_buf, 1u, (size_t)sz, fp);
        fclose(fp);
        ptx_buf[rd] = '\0';

        cr = g_cuda.cuModuleLoadData(&g_cuda.module, ptx_buf);
        free(ptx_buf);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }

        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_scan_drives, g_cuda.module, "t4_scan_drives_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_build_table, g_cuda.module, "t4_build_table_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_fold_coop8_1drive, g_cuda.module, "t4_fold_coop8_1drive_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_fold_panel, g_cuda.module, "t4_fold_panel_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_fold_full576_fallback, g_cuda.module, "t4_fold_full576_fallback_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_int8_pack_a, g_cuda.module, "int8_subset8_pack_a_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_int8_pack_a_strided, g_cuda.module, "int8_subset8_pack_a_strided_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_int8_acquire_b, g_cuda.module, "int8_nibble4_acquire_b_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_int8_read_tiled, g_cuda.module, "int8_subset8_read_tiled_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_int8_direct_imul, g_cuda.module, "int8_direct_imul_tiled_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_int8_accum_i64, g_cuda.module, "int8_accum_i32_to_i64_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_max_abs, g_cuda.module, "incidence_max_abs_blocks_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_z_d1, g_cuda.module, "incidence_radix5_z_d1_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_stage0, g_cuda.module, "incidence_radix5_stage0_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_stage, g_cuda.module, "incidence_radix5_stage_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_final_z, g_cuda.module, "incidence_radix5_final_z_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_col_vdot, g_cuda.module, "incidence_col_sum_and_vdot_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_ktap_gather, g_cuda.module, "incidence_ktap_gather_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_hybrid_gather, g_cuda.module, "incidence_hybrid_gather_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        g_cuda.has_proj_prefix_ptx = (
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_pp_s0_i32, g_cuda.module, "incidence_proj_prefix_stage0_i32_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_pp_stg_i32, g_cuda.module, "incidence_proj_prefix_stage_i32_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_pp_fin_i32, g_cuda.module, "incidence_proj_prefix_final_i32_to_i64_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_pp_s0_i64, g_cuda.module, "incidence_proj_prefix_stage0_i64_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_pp_stg_i64, g_cuda.module, "incidence_proj_prefix_stage_i64_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_pp_fin_i64, g_cuda.module, "incidence_proj_prefix_final_i64_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_ktap_gather_strided, g_cuda.module, "incidence_ktap_gather_strided_z_ptx") == 0 &&
            g_cuda.cuModuleGetFunction(&g_cuda.fn_inc_hybrid_gather_strided, g_cuda.module, "incidence_hybrid_gather_strided_z_ptx") == 0
        ) ? 1 : 0;
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_gemv, g_cuda.module, "cb12_gemv_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_unpack, g_cuda.module, "cb12_unpack_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_gemv, g_cuda.module, "cb10_gemv_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_gated_mlp_gemv, g_cuda.module, "cb10_gated_mlp_gemv_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_gated_mlp_gemv, g_cuda.module, "cb12_gated_mlp_gemv_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_unpack, g_cuda.module, "cb10_unpack_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_tiled_gemm_sm70, g_cuda.module, "cb10_tiled_gemm_sm70_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_tiled_gemm_sm70, g_cuda.module, "cb12_tiled_gemm_sm70_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_gather_rows, g_cuda.module, "cb12_gather_rows_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_gather_rows, g_cuda.module, "cb10_gather_rows_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_bccb_2d_fused_bf16, g_cuda.module, "bccb_2d_fused_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_bccb_2d_fused_f32, g_cuda.module, "bccb_2d_fused_f32_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_i576_check_finite, g_cuda.module, "i576_check_bf16_finite_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_i576_add_bf16, g_cuda.module, "i576_add_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_i576_add_inplace, g_cuda.module, "i576_add_inplace_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_i576_project_bf16, g_cuda.module, "i576_project_to_bf16_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_t4_fold_to_i576, g_cuda.module, "t4_fold_to_i576_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_t4_fold_full576_to_i576_fb, g_cuda.module, "t4_fold_full576_to_i576_fallback_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_t5_k64_build_table, g_cuda.module, "t5_k64_build_table_i64_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        cr = g_cuda.cuModuleGetFunction(&g_cuda.fn_t5_k64_fold, g_cuda.module, "t5_k64_fold_i64_ptx");
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }

        /* Auto-detect SM 8.0+ (Ampere/Ada/Hopper/Blackwell) hardware `mma.sync` Tensor-Core PTX */
        g_cuda.cc_major = 7;
        g_cuda.has_sm80_mma = 0;
        g_cuda.module_sm80 = NULL;
        if (g_cuda.cuDeviceGetAttribute) {
            CUdevice cur_dev = 0;
            if (!g_cuda.cuCtxGetDevice || g_cuda.cuCtxGetDevice(&cur_dev) != 0) {
                (void)g_cuda.cuDeviceGet(&cur_dev, 0);
            }
            int cc_maj = 0;
            /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75 */
            if (g_cuda.cuDeviceGetAttribute(&cc_maj, 75, cur_dev) == 0 && cc_maj > 0) {
                g_cuda.cc_major = cc_maj;
            }
        }
        if (g_cuda.cc_major >= 8) {
            char sm80_path[1024];
            derive_sibling_ptx_path(eff_ptx, "t4_cb_mma_sm80.ptx", sm80_path, sizeof(sm80_path));
            if (sm80_path[0] != '\0') {
                FILE *fp80 = t4_fopen_rb(sm80_path);
                if (fp80) {
                    if (fseek(fp80, 0, SEEK_END) == 0) {
                        long sz80 = ftell(fp80);
                        if (sz80 > 0) {
                            rewind(fp80);
                            char *buf80 = (char *)malloc((size_t)sz80 + 1u);
                            if (buf80) {
                                size_t rd80 = fread(buf80, 1u, (size_t)sz80, fp80);
                                buf80[rd80] = '\0';
                                if (g_cuda.cuModuleLoadData(&g_cuda.module_sm80, buf80) == 0 && g_cuda.module_sm80 != NULL) {
                                    CUresult r0 = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_mma_gemm_sm80, g_cuda.module_sm80, "cb10_mma_gemm_sm80_ptx");
                                    CUresult r1 = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_mma_gemm_sm80, g_cuda.module_sm80, "cb12_mma_gemm_sm80_ptx");
                                    CUresult r2 = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb10_gated_mlp_mma_sm80, g_cuda.module_sm80, "cb10_gated_mlp_mma_sm80_ptx");
                                    CUresult r3 = g_cuda.cuModuleGetFunction(&g_cuda.fn_cb12_gated_mlp_mma_sm80, g_cuda.module_sm80, "cb12_gated_mlp_mma_sm80_ptx");
                                    if (r0 == 0 && r1 == 0 && r2 == 0 && r3 == 0) {
                                        g_cuda.has_sm80_mma = 1;
                                    } else {
                                        if (g_cuda.cuModuleUnload) {
                                            (void)g_cuda.cuModuleUnload(g_cuda.module_sm80);
                                        }
                                        g_cuda.module_sm80 = NULL;
                                    }
                                }
                                free(buf80);
                            }
                        }
                    }
                    fclose(fp80);
                }
            }
        }

        if (g_cuda.cuEventCreate && !g_cuda.ws_done_event) {
            /* CU_EVENT_DISABLE_TIMING = 0x2u: lightweight GPU-only stream ordering event */
            (void)g_cuda.cuEventCreate(&g_cuda.ws_done_event, 0x2u);
        }
        g_cuda.module_ctx = cur;
        g_cuda.module_ready = 1;
    }

    return T4_OK;
}

static int ensure_gpu_workspace_locked(uint32_t nb4, uint32_t max_pw_stride) {
    CUresult cr;
    if (g_cuda.ws_s_min == 0ULL) {
        cr = g_cuda.cuMemAlloc(&g_cuda.ws_s_min, 256u);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
    }
    if (g_cuda.ws_mag_bits == 0ULL) {
        cr = g_cuda.cuMemAlloc(&g_cuda.ws_mag_bits, 256u);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
    }
    if (g_cuda.ws_flags == 0ULL) {
        cr = g_cuda.cuMemAlloc(&g_cuda.ws_flags, 256u);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
    }
    size_t req_bytes = (size_t)nb4 * 81u * (size_t)max_pw_stride * sizeof(int64_t);
    if (req_bytes < 4096u) req_bytes = 4096u;
    if (g_cuda.ws_t4_panel_bytes < req_bytes) {
        if (g_cuda.ws_t4_panel != 0ULL) {
            sync_last_stream_or_ctx_locked();
            g_cuda.cuMemFree(g_cuda.ws_t4_panel);
            g_cuda.ws_t4_panel = 0ULL;
            g_cuda.ws_t4_panel_bytes = 0u;
        }
        cr = g_cuda.cuMemAlloc(&g_cuda.ws_t4_panel, req_bytes);
        if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
        g_cuda.ws_t4_panel_bytes = req_bytes;
    }
    return T4_OK;
}

typedef struct T4GpuPlan {
    uint32_t      num_banks;
    uint32_t      total_rows;
    uint32_t      columns;
    uint32_t      eff_columns;
    uint32_t      has_affine_bias;
    uint32_t      num_blocks4;
    uint32_t      slots_is_u16;
    uint32_t      has_nonempty_row;
    uint32_t      max_nonempty_row_extra;
    uint64_t      vram_bytes;
    CompiledBank *banks;
    CUdeviceptr   d_rows;
    CUdeviceptr   d_planes;
    CUdeviceptr   d_slots_u16;
    CUdeviceptr   d_slots_u32;
} T4GpuPlan;

T4_API int32_t t4_gpu_is_available(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int rc = ensure_cuda_driver_loaded_locked();
    int avail = 0;
    if (rc == T4_OK && g_cuda.cuDeviceGet) {
        CUdevice dev = 0;
        if (g_cuda.cuDeviceGet(&dev, 0) == 0) {
            avail = 1;
        }
    }
    t4_mutex_unlock(&g_cuda.ws_cs);
    return avail;
}

T4_API int32_t t4_gpu_last_cu_error(void) {
    return (int32_t)g_cuda.last_err;
}

T4_API uint64_t t4_gpu_workspace_vram_bytes(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t total = 0ULL;
    if (g_cuda.ws_s_min)       total += 256ULL;
    if (g_cuda.ws_mag_bits)    total += 256ULL;
    if (g_cuda.ws_flags)       total += 256ULL;
    if (g_cuda.ws_t4_panel)    total += (uint64_t)g_cuda.ws_t4_panel_bytes;
    if (g_cuda.ws_stage_buf)   total += (uint64_t)g_cuda.ws_stage_bytes;
    if (g_cuda.ws_inc_max_buf) total += 2048ULL;
    if (g_cuda.ws_inc_buf)     total += (uint64_t)g_cuda.ws_inc_bytes;
    if (g_cuda.ws_t5_table)    total += (uint64_t)g_cuda.ws_t5_table_bytes;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return total;
}

T4_API void t4_gpu_release_workspace(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    t4_gpu_cb_stream_release_ring_locked();
    if (g_cuda.loaded && g_cuda.cuMemFree) {
        sync_last_stream_or_ctx_locked();
        if (g_cuda.ws_done_event && g_cuda.cuEventDestroy) {
            g_cuda.cuEventDestroy(g_cuda.ws_done_event);
            g_cuda.ws_done_event = NULL;
        }
        if (g_cuda.ws_s_min)       { g_cuda.cuMemFree(g_cuda.ws_s_min); g_cuda.ws_s_min = 0ULL; }
        if (g_cuda.ws_mag_bits)    { g_cuda.cuMemFree(g_cuda.ws_mag_bits); g_cuda.ws_mag_bits = 0ULL; }
        if (g_cuda.ws_flags)       { g_cuda.cuMemFree(g_cuda.ws_flags); g_cuda.ws_flags = 0ULL; }
        if (g_cuda.ws_t4_panel)    { g_cuda.cuMemFree(g_cuda.ws_t4_panel); g_cuda.ws_t4_panel = 0ULL; }
        if (g_cuda.ws_stage_buf)   { g_cuda.cuMemFree(g_cuda.ws_stage_buf); g_cuda.ws_stage_buf = 0ULL; }
        if (g_cuda.ws_inc_max_buf) { g_cuda.cuMemFree(g_cuda.ws_inc_max_buf); g_cuda.ws_inc_max_buf = 0ULL; }
        if (g_cuda.ws_inc_buf)     { g_cuda.cuMemFree(g_cuda.ws_inc_buf); g_cuda.ws_inc_buf = 0ULL; }
        if (g_cuda.ws_t5_table)    { g_cuda.cuMemFree(g_cuda.ws_t5_table); g_cuda.ws_t5_table = 0ULL; }
        g_cuda.ws_t4_panel_bytes = 0u;
        g_cuda.ws_stage_bytes = 0u;
        g_cuda.ws_inc_bytes = 0u;
        g_cuda.ws_t5_table_bytes = 0u;
        g_cuda.ws_has_last_stream = 0;
        g_cuda.ws_event_recorded = 0;
        g_cuda.ws_last_stream = NULL;
        if (g_cuda.cuEventCreate && g_cuda.module_ready) {
            (void)g_cuda.cuEventCreate(&g_cuda.ws_done_event, 0x2u);
        }
    }
    t4_mutex_unlock(&g_cuda.ws_cs);
}

T4_API void t4_gpu_plan_destroy(T4GpuPlan *gplan) {
    if (!gplan) return;
    if (g_cuda.loaded && g_cuda.cuMemFree) {
        if (gplan->d_rows)      g_cuda.cuMemFree(gplan->d_rows);
        if (gplan->d_planes)    g_cuda.cuMemFree(gplan->d_planes);
        if (gplan->d_slots_u16) g_cuda.cuMemFree(gplan->d_slots_u16);
        if (gplan->d_slots_u32) g_cuda.cuMemFree(gplan->d_slots_u32);
    }
    free(gplan->banks);
    free(gplan);
}

T4_API uint64_t t4_gpu_plan_vram_bytes(const T4GpuPlan *gplan) {
    return gplan ? gplan->vram_bytes : 0ULL;
}

T4_API int32_t t4_gpu_init_ptx(const char *ptx_path) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t rc = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_plan_upload(
    const T4Plan *cpu_plan,
    const char *ptx_path,
    T4GpuPlan **out_gpu_plan
) {
    if (!cpu_plan || !out_gpu_plan) return T4_ERR_BAD_ARGUMENT;
    *out_gpu_plan = NULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (st != T4_OK) return st;

    T4PlanDeviceView view;
    if (rust_t4_plan_get_device_view(cpu_plan, &view) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }

    T4GpuPlan *gp = (T4GpuPlan *)calloc(1u, sizeof(T4GpuPlan));
    if (!gp) return T4_ERR_ALLOCATION_FAILED;
    gp->banks = (CompiledBank *)malloc((size_t)view.num_banks * sizeof(CompiledBank));
    if (!gp->banks) { free(gp); return T4_ERR_ALLOCATION_FAILED; }
    memcpy(gp->banks, view.banks_ptr, (size_t)view.num_banks * sizeof(CompiledBank));

    gp->num_banks = view.num_banks;
    gp->total_rows = view.total_rows;
    gp->columns = view.columns;
    gp->eff_columns = view.eff_columns;
    gp->has_affine_bias = view.has_affine_bias;
    gp->num_blocks4 = view.num_blocks4;
    gp->slots_is_u16 = view.slots_is_u16;
    gp->has_nonempty_row = view.has_nonempty_row;
    gp->max_nonempty_row_extra = view.max_nonempty_row_extra;

    size_t rows_bytes = (size_t)(view.total_rows > 0u ? view.total_rows : 1u) * sizeof(CompiledRow);
    size_t planes_bytes = (size_t)(view.num_planes > 0u ? view.num_planes : 1u) * sizeof(CsdPlane);
    size_t slots_cnt = (size_t)(view.num_slots > 0u ? view.num_slots : 1u);
    size_t slots_bytes = view.slots_is_u16 ? (slots_cnt * sizeof(uint16_t)) : (slots_cnt * sizeof(uint32_t));

    CUresult cr = g_cuda.cuMemAlloc(&gp->d_rows, rows_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemcpyHtoD(gp->d_rows, view.rows_ptr, rows_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }

    cr = g_cuda.cuMemAlloc(&gp->d_planes, planes_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
    if (view.num_planes > 0u) {
        cr = g_cuda.cuMemcpyHtoD(gp->d_planes, view.planes_ptr, (size_t)view.num_planes * sizeof(CsdPlane));
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    if (view.slots_is_u16) {
        cr = g_cuda.cuMemAlloc(&gp->d_slots_u16, slots_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
        if (view.num_slots > 0u) {
            cr = g_cuda.cuMemcpyHtoD(gp->d_slots_u16, view.slots_u16_ptr, (size_t)view.num_slots * sizeof(uint16_t));
            if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
        }
    } else {
        cr = g_cuda.cuMemAlloc(&gp->d_slots_u32, slots_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
        if (view.num_slots > 0u) {
            cr = g_cuda.cuMemcpyHtoD(gp->d_slots_u32, view.slots_u32_ptr, (size_t)view.num_slots * sizeof(uint32_t));
            if (cr != 0) { g_cuda.last_err = cr; t4_gpu_plan_destroy(gp); return T4_ERR_CUDA; }
        }
    }

    gp->vram_bytes = (uint64_t)rows_bytes + (uint64_t)planes_bytes + (uint64_t)slots_bytes;
    *out_gpu_plan = gp;
    return T4_OK;
}

static int32_t launch_t4_ptx_on_plan_locked(
    const T4GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_drives_bf16,
    const uint64_t *d_bank_outputs,
    const uint64_t *d_bank_biases,
    CUstream stream
) {
    if (gp->has_affine_bias != 0u && d_bank_biases != NULL) {
        for (uint32_t bi = 0u; bi < gp->num_banks; bi++) {
            if (d_bank_biases[bi] != 0ULL) {
                return T4_ERR_BAD_ARGUMENT;
            }
        }
    }

    uint32_t max_stride = (num_drives == 1u) ? 1u
        : ((num_drives <= 4u) ? 4u : ((num_drives <= 8u) ? 8u : ((num_drives <= 16u) ? 16u : 32u)));

    int32_t ws_rc = ensure_gpu_workspace_locked(gp->num_blocks4, max_stride);
    if (ws_rc != T4_OK) {
        return ws_rc;
    }

    uint32_t cols_packed = gp->columns | (gp->has_affine_bias ? T4_COL_FLAG_AFFINE_BIAS : 0u);
    uint32_t nb4 = gp->num_blocks4;
    uint32_t is_u16 = gp->slots_is_u16;
    uint32_t max_extra = gp->max_nonempty_row_extra;
    CUdeviceptr d_rows = gp->d_rows;
    CUdeviceptr d_planes = gp->d_planes;
    CUdeviceptr d_s16 = gp->d_slots_u16;
    CUdeviceptr d_s32 = gp->d_slots_u32;
    CUdeviceptr ws_s_min = g_cuda.ws_s_min;
    CUdeviceptr ws_mag = g_cuda.ws_mag_bits;
    CUdeviceptr ws_flg = g_cuda.ws_flags;
    CUdeviceptr ws_any_wide = g_cuda.ws_flags + 128ULL;
    CUdeviceptr ws_tbl = g_cuda.ws_t4_panel;

    for (uint32_t d0 = 0u; d0 < num_drives; d0 += 32u) {
        uint32_t pw = ((num_drives - d0) < 32u) ? (num_drives - d0) : 32u;
        uint32_t pw_shift = (pw == 1u) ? 0u
            : ((pw <= 4u) ? 2u : ((pw <= 8u) ? 3u : ((pw <= 16u) ? 4u : 5u)));

        /* 1a. Scan drive exponent spans in a single CTA (pw * 32 <= 1024 threads) */
        void *scan_args[9] = {
            &d_drives_bf16, &cols_packed, &d0, &pw, &max_extra,
            &ws_s_min, &ws_mag, &ws_flg, &ws_any_wide
        };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_scan_drives,
            1u, 1u, 1u,
            pw * 32u, 1u, 1u,
            0u, stream, scan_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }

        /* 1b. Build shared 36-addition 4-column T4 input table once for all banks */
        uint32_t total_tbl_threads = nb4 << pw_shift;
        uint32_t tbl_grid = (total_tbl_threads + 127u) / 128u;
        if (tbl_grid == 0u) tbl_grid = 1u;
        void *tbl_args[9] = {
            &d_drives_bf16, &cols_packed, &nb4, &d0, &pw, &pw_shift,
            &ws_s_min, &ws_flg, &ws_tbl
        };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_build_table,
            tbl_grid, 1u, 1u,
            128u, 1u, 1u,
            0u, stream, tbl_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }

        /* 2. Fold Horner bit-planes across up to 3 fused sibling banks per kernel launch! */
        for (uint32_t b_chunk = 0u; b_chunk < gp->num_banks; b_chunk += 3u) {
            uint32_t nb_here = ((gp->num_banks - b_chunk) < 3u) ? (gp->num_banks - b_chunk) : 3u;
            uint32_t row_base = gp->banks[b_chunk].row_start;
            uint32_t m0 = gp->banks[b_chunk].num_rows;
            uint32_t m1 = (nb_here >= 2u) ? gp->banks[b_chunk + 1u].num_rows : 0u;
            uint32_t m2 = (nb_here >= 3u) ? gp->banks[b_chunk + 2u].num_rows : 0u;

            uint32_t b0_end = m0;
            uint32_t b1_end = m0 + m1;
            uint32_t b2_end = m0 + m1 + m2;
            uint32_t row_limit = row_base + b2_end;
            if (b2_end == 0u) continue;

            CUdeviceptr out0 = d_bank_outputs[b_chunk];
            CUdeviceptr out1 = (nb_here >= 2u) ? d_bank_outputs[b_chunk + 1u] : 0ULL;
            CUdeviceptr out2 = (nb_here >= 3u) ? d_bank_outputs[b_chunk + 2u] : 0ULL;

            CUdeviceptr bias0 = (d_bank_biases != NULL) ? d_bank_biases[b_chunk] : 0ULL;
            CUdeviceptr bias1 = (d_bank_biases != NULL && nb_here >= 2u) ? d_bank_biases[b_chunk + 1u] : 0ULL;
            CUdeviceptr bias2 = (d_bank_biases != NULL && nb_here >= 3u) ? d_bank_biases[b_chunk + 2u] : 0ULL;

            if (pw == 1u) {
                uint32_t grid_rows = (b2_end + 31u) / 32u;
                void *fold1_args[22] = {
                    &d_rows, &d_planes, &d_s16, &d_s32, &is_u16, &nb4,
                    &row_base, &row_limit, &d0,
                    &ws_s_min, &ws_mag, &ws_flg, &ws_tbl,
                    &b0_end, &b1_end, &b2_end,
                    &out0, &out1, &out2,
                    &bias0, &bias1, &bias2
                };
                cr = g_cuda.cuLaunchKernel(
                    g_cuda.fn_fold_coop8_1drive,
                    grid_rows, 1u, 1u,
                    256u, 1u, 1u,
                    0u, stream, fold1_args, NULL
                );
            } else {
                /* 1 full 32-lane warp per row across all pw_stride in {4, 8, 16, 32} */
                uint32_t total_work = b2_end * 32u;
                uint32_t grid_panel = (total_work + 127u) / 128u;
                void *foldp_args[24] = {
                    &d_rows, &d_planes, &d_s16, &d_s32, &is_u16, &nb4,
                    &row_base, &row_limit, &d0, &pw, &pw_shift,
                    &ws_s_min, &ws_mag, &ws_flg, &ws_tbl,
                    &b0_end, &b1_end, &b2_end,
                    &out0, &out1, &out2,
                    &bias0, &bias1, &bias2
                };
                cr = g_cuda.cuLaunchKernel(
                    g_cuda.fn_fold_panel,
                    grid_panel, 1u, 1u,
                    128u, 1u, 1u,
                    0u, stream, foldp_args, NULL
                );
            }
            if (cr != 0) {
                g_cuda.last_err = cr;
                return T4_ERR_CUDA;
            }

            /* 2c. Cold Full576 fallback kernel (instant 1-read early return when *ws_any_wide == 0;
             * all 576-bit limbs live in Reg576 registers -> 0 `.local` bytes across entire PTX!) */
            uint32_t fb_work = b2_end * pw;
            uint32_t fb_grid = (fb_work + 127u) / 128u;
            if (fb_grid == 0u) fb_grid = 1u;
            void *fb_args[22] = {
                &ws_any_wide,
                &d_rows, &d_planes, &d_s16, &d_s32, &is_u16, &cols_packed,
                &row_base, &row_limit, &d0, &pw,
                &d_drives_bf16, &ws_flg,
                &b0_end, &b1_end, &b2_end,
                &out0, &out1, &out2,
                &bias0, &bias1, &bias2
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_fold_full576_fallback,
                fb_grid, 1u, 1u,
                128u, 1u, 1u,
                0u, stream, fb_args, NULL
            );
            if (cr != 0) {
                g_cuda.last_err = cr;
                return T4_ERR_CUDA;
            }
        }
    }

    /* Track active stream; record completion event lazily ONLY when a different CUDA stream arrives! */
    g_cuda.ws_last_stream = stream;
    g_cuda.ws_has_last_stream = 1;
    g_cuda.ws_event_recorded = 0;

    return T4_OK;
}

static void order_workspace_across_streams_locked(CUstream stream) {
    if (g_cuda.ws_has_last_stream && g_cuda.ws_last_stream != stream) {
        int ordered = 0;
        if (g_cuda.ws_done_event && g_cuda.cuEventRecord && g_cuda.cuStreamWaitEvent) {
            CUresult er = g_cuda.ws_event_recorded
                ? 0
                : g_cuda.cuEventRecord(g_cuda.ws_done_event, g_cuda.ws_last_stream);
            if (er == 0) {
                g_cuda.ws_event_recorded = 1;
                if (g_cuda.cuStreamWaitEvent(stream, g_cuda.ws_done_event, 0u) == 0) {
                    ordered = 1;
                }
            }
        }
        if (!ordered) {
            sync_last_stream_or_ctx_locked();
        }
    }
}

/*
 * Zero-Sync GPU Execution directly on PyTorch CUDA device pointers (`CUdeviceptr`)
 * on caller's `cuda_stream` (`torch.cuda.current_stream().cuda_stream`).
 */
T4_API int32_t t4_gpu_execute_dev(
    const T4GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_drives_bf16,
    const uint64_t *d_bank_outputs,
    const uint64_t *d_bank_biases,
    uint64_t cuda_stream_handle
) {
    if (!gp || num_drives == 0u || d_drives_bf16 == 0ULL || !d_bank_outputs) {
        return T4_ERR_BAD_ARGUMENT;
    }

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(NULL);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    order_workspace_across_streams_locked(stream);
    int32_t rc = launch_t4_ptx_on_plan_locked(
        gp, num_drives, d_drives_bf16, d_bank_outputs, d_bank_biases, stream
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

/*
 * Zero-Malloc Pinned-Host Async-Streamed GPU Plan for VRAM-Constrained Overflow Layers:
 * Pins a page-aligned contiguous host buffer once (`VirtualAlloc`/`posix_memalign` + `cuMemHostRegister`)
 * and streams via a single `cuMemcpyHtoDAsync` burst into one reusable `ws_stage_buf`.
 */
typedef struct T4GpuStreamPlan {
    uint32_t      num_banks;
    uint32_t      total_rows;
    uint32_t      columns;
    uint32_t      eff_columns;
    uint32_t      has_affine_bias;
    uint32_t      num_blocks4;
    uint32_t      slots_is_u16;
    uint32_t      has_nonempty_row;
    uint32_t      max_nonempty_row_extra;
    int           is_pinned;
    size_t        planes_offset;
    size_t        slots_offset;
    size_t        total_bytes;
    CompiledBank *banks;
    uint8_t      *host_block;
} T4GpuStreamPlan;

static size_t align_up_256(size_t x) {
    return (x + 255u) & ~(size_t)255u;
}

T4_API void t4_gpu_stream_plan_destroy(T4GpuStreamPlan *sp) {
    if (!sp) return;
    if (sp->host_block) {
        if (sp->is_pinned && g_cuda.loaded && g_cuda.cuMemHostUnregister) {
            t4_mutex_lock(&g_cuda.ws_cs);
            sync_last_stream_or_ctx_locked();
            g_cuda.cuMemHostUnregister(sp->host_block);
            t4_mutex_unlock(&g_cuda.ws_cs);
        }
        t4_page_free(sp->host_block);
    }
    free(sp->banks);
    free(sp);
}

T4_API int32_t t4_gpu_stream_plan_create(
    const T4Plan *cpu_plan,
    const char *ptx_path,
    T4GpuStreamPlan **out_stream_plan
) {
    if (!cpu_plan || !out_stream_plan) return T4_ERR_BAD_ARGUMENT;
    *out_stream_plan = NULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (st != T4_OK) return st;

    T4PlanDeviceView view;
    if (rust_t4_plan_get_device_view(cpu_plan, &view) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }

    T4GpuStreamPlan *sp = (T4GpuStreamPlan *)calloc(1u, sizeof(T4GpuStreamPlan));
    if (!sp) return T4_ERR_ALLOCATION_FAILED;
    sp->banks = (CompiledBank *)malloc((size_t)view.num_banks * sizeof(CompiledBank));
    if (!sp->banks) { free(sp); return T4_ERR_ALLOCATION_FAILED; }
    memcpy(sp->banks, view.banks_ptr, (size_t)view.num_banks * sizeof(CompiledBank));

    sp->num_banks = view.num_banks;
    sp->total_rows = view.total_rows;
    sp->columns = view.columns;
    sp->eff_columns = view.eff_columns;
    sp->has_affine_bias = view.has_affine_bias;
    sp->num_blocks4 = view.num_blocks4;
    sp->slots_is_u16 = view.slots_is_u16;
    sp->has_nonempty_row = view.has_nonempty_row;
    sp->max_nonempty_row_extra = view.max_nonempty_row_extra;

    size_t rows_bytes = (size_t)(view.total_rows > 0u ? view.total_rows : 1u) * sizeof(CompiledRow);
    size_t planes_bytes = (size_t)(view.num_planes > 0u ? view.num_planes : 1u) * sizeof(CsdPlane);
    size_t slots_cnt = (size_t)(view.num_slots > 0u ? view.num_slots : 1u);
    size_t slots_bytes = view.slots_is_u16 ? (slots_cnt * sizeof(uint16_t)) : (slots_cnt * sizeof(uint32_t));

    size_t planes_off = align_up_256(rows_bytes);
    size_t slots_off = align_up_256(planes_off + planes_bytes);
    size_t total_bytes = align_up_256(slots_off + slots_bytes);

    uint8_t *blk = t4_page_alloc(total_bytes);
    if (!blk) {
        t4_gpu_stream_plan_destroy(sp);
        return T4_ERR_ALLOCATION_FAILED;
    }
    memcpy(blk, view.rows_ptr, rows_bytes);
    if (view.num_planes > 0u) {
        memcpy(blk + planes_off, view.planes_ptr, (size_t)view.num_planes * sizeof(CsdPlane));
    }
    if (view.num_slots > 0u) {
        if (view.slots_is_u16) {
            memcpy(blk + slots_off, view.slots_u16_ptr, (size_t)view.num_slots * sizeof(uint16_t));
        } else {
            memcpy(blk + slots_off, view.slots_u32_ptr, (size_t)view.num_slots * sizeof(uint32_t));
        }
    }

    sp->host_block = blk;
    sp->planes_offset = planes_off;
    sp->slots_offset = slots_off;
    sp->total_bytes = total_bytes;
    if (g_cuda.cuMemHostRegister) {
        if (g_cuda.cuMemHostRegister(blk, total_bytes, 0u) == 0) {
            sp->is_pinned = 1;
        }
    }

    *out_stream_plan = sp;
    return T4_OK;
}

T4_API int32_t t4_gpu_execute_stream_dev(
    const T4GpuStreamPlan *sp,
    uint32_t num_drives,
    uint64_t d_drives_bf16,
    const uint64_t *d_bank_outputs,
    const uint64_t *d_bank_biases,
    uint64_t cuda_stream_handle
) {
    if (!sp || num_drives == 0u || d_drives_bf16 == 0ULL || !d_bank_outputs) {
        return T4_ERR_BAD_ARGUMENT;
    }

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);

    int32_t ctx_rc = ensure_cuda_context_and_ptx(NULL);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }

    order_workspace_across_streams_locked(stream);

    if (g_cuda.ws_stage_bytes < sp->total_bytes) {
        if (g_cuda.ws_stage_buf != 0ULL) {
            sync_last_stream_or_ctx_locked();
            g_cuda.cuMemFree(g_cuda.ws_stage_buf);
            g_cuda.ws_stage_buf = 0ULL;
            g_cuda.ws_stage_bytes = 0u;
        }
        CUresult cr_alloc = g_cuda.cuMemAlloc(&g_cuda.ws_stage_buf, sp->total_bytes);
        if (cr_alloc != 0) {
            g_cuda.last_err = cr_alloc;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }
        g_cuda.ws_stage_bytes = sp->total_bytes;
    }

    CUresult cr_cp;
    if (g_cuda.cuMemcpyHtoDAsync) {
        cr_cp = g_cuda.cuMemcpyHtoDAsync(g_cuda.ws_stage_buf, sp->host_block, sp->total_bytes, stream);
    } else {
        cr_cp = g_cuda.cuMemcpyHtoD(g_cuda.ws_stage_buf, sp->host_block, sp->total_bytes);
    }
    if (cr_cp != 0) {
        g_cuda.last_err = cr_cp;
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    T4GpuPlan temp_gp;
    memset(&temp_gp, 0, sizeof(temp_gp));
    temp_gp.num_banks = sp->num_banks;
    temp_gp.total_rows = sp->total_rows;
    temp_gp.columns = sp->columns;
    temp_gp.eff_columns = sp->eff_columns;
    temp_gp.has_affine_bias = sp->has_affine_bias;
    temp_gp.num_blocks4 = sp->num_blocks4;
    temp_gp.slots_is_u16 = sp->slots_is_u16;
    temp_gp.has_nonempty_row = sp->has_nonempty_row;
    temp_gp.max_nonempty_row_extra = sp->max_nonempty_row_extra;
    temp_gp.vram_bytes = (uint64_t)sp->total_bytes;
    temp_gp.banks = sp->banks;
    temp_gp.d_rows = g_cuda.ws_stage_buf;
    temp_gp.d_planes = g_cuda.ws_stage_buf + (CUdeviceptr)sp->planes_offset;
    if (sp->slots_is_u16) {
        temp_gp.d_slots_u16 = g_cuda.ws_stage_buf + (CUdeviceptr)sp->slots_offset;
    } else {
        temp_gp.d_slots_u32 = g_cuda.ws_stage_buf + (CUdeviceptr)sp->slots_offset;
    }

    int32_t rc = launch_t4_ptx_on_plan_locked(
        &temp_gp, num_drives, d_drives_bf16, d_bank_outputs, d_bank_biases, stream
    );

    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

/* =========================================================================
 * 3. Zero-Multiplier Signed-Byte (`INT8 x INT8 -> INT32 / INT64`) GPU PTX Launchers
 * ========================================================================= */

/* At k == 131,072 an all-(-128) signed-byte dot product equals +2^31 > INT32_MAX.
 * Direct INT32 output launchers enforce k <= 131,071; unbounded-K contractions use
 * `t4_gpu_int8_zero_mul_wide_i64_dev` (chunked K_chunk <= 65,536 -> exact INT64). */
#define T4_INT8_I32_MAX_K     131071u
#define T4_INT8_WIDE_CHUNK_K  65536u
#define T4_CUDA_MAX_GRID_X    0x7FFFFFFFULL

T4_API int32_t t4_gpu_int8_pack_a_dev(
    const char *ptx_path,
    uint64_t d_a_i8,
    uint64_t d_masks_u64,
    uint32_t m,
    uint32_t k,
    uint64_t cuda_stream_handle
) {
    if (m == 0u || k == 0u || d_a_i8 == 0ULL || d_masks_u64 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t groups8 = ((uint64_t)k + 7ULL) >> 3;
    uint64_t total = (uint64_t)m * groups8;
    if (total > T4_CUDA_MAX_GRID_X * 128ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t grid = (uint32_t)((total + 127ULL) / 128ULL);

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(ptx_path);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    void *args[4] = { &d_a_i8, &d_masks_u64, &m, &k };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_pack_a,
        grid, 1u, 1u,
        128u, 1u, 1u,
        0u, stream, args, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_int8_zero_mul_prepared_dev(
    const char *ptx_path,
    uint64_t d_masks_u64,
    uint64_t d_b_i8,
    uint64_t d_nibble_i16,
    uint64_t d_out_i32,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    uint64_t cuda_stream_handle
) {
    if (m == 0u || k == 0u || k > T4_INT8_I32_MAX_K || n == 0u || d_masks_u64 == 0ULL ||
        d_b_i8 == 0ULL || d_nibble_i16 == 0ULL || d_out_i32 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t groups4 = ((uint64_t)k + 3ULL) >> 2;
    uint64_t pairs_n = ((uint64_t)n + 1ULL) >> 1;
    uint64_t acq_total = groups4 * pairs_n;
    uint64_t tiles_m = ((uint64_t)m + 63ULL) >> 6;
    uint64_t tiles_n = ((uint64_t)n + 63ULL) >> 6;
    uint64_t rd_grid64 = tiles_m * tiles_n;
    if (acq_total > T4_CUDA_MAX_GRID_X * 128ULL || rd_grid64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t acq_grid = (uint32_t)((acq_total + 127ULL) / 128ULL);
    uint32_t rd_grid = (uint32_t)rd_grid64;

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(ptx_path);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }

    void *acq_args[4] = { &d_b_i8, &d_nibble_i16, &k, &n };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_acquire_b,
        acq_grid, 1u, 1u,
        128u, 1u, 1u,
        0u, stream, acq_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    void *rd_args[6] = { &d_masks_u64, &d_nibble_i16, &d_out_i32, &m, &k, &n };
    cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_read_tiled,
        rd_grid, 1u, 1u,
        512u, 1u, 1u,
        0u, stream, rd_args, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_int8_zero_mul_cold_dev(
    const char *ptx_path,
    uint64_t d_a_i8,
    uint64_t d_b_i8,
    uint64_t d_masks_u64,
    uint64_t d_nibble_i16,
    uint64_t d_out_i32,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    uint64_t cuda_stream_handle
) {
    if (m == 0u || k == 0u || k > T4_INT8_I32_MAX_K || n == 0u || d_a_i8 == 0ULL || d_b_i8 == 0ULL ||
        d_masks_u64 == 0ULL || d_nibble_i16 == 0ULL || d_out_i32 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t groups8 = ((uint64_t)k + 7ULL) >> 3;
    uint64_t pack_total = (uint64_t)m * groups8;
    uint64_t groups4 = ((uint64_t)k + 3ULL) >> 2;
    uint64_t pairs_n = ((uint64_t)n + 1ULL) >> 1;
    uint64_t acq_total = groups4 * pairs_n;
    uint64_t tiles_m = ((uint64_t)m + 63ULL) >> 6;
    uint64_t tiles_n = ((uint64_t)n + 63ULL) >> 6;
    uint64_t rd_grid64 = tiles_m * tiles_n;
    if (pack_total > T4_CUDA_MAX_GRID_X * 128ULL ||
        acq_total > T4_CUDA_MAX_GRID_X * 128ULL ||
        rd_grid64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t pack_grid = (uint32_t)((pack_total + 127ULL) / 128ULL);
    uint32_t acq_grid = (uint32_t)((acq_total + 127ULL) / 128ULL);
    uint32_t rd_grid = (uint32_t)rd_grid64;

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(ptx_path);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }

    void *pack_args[4] = { &d_a_i8, &d_masks_u64, &m, &k };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_pack_a,
        pack_grid, 1u, 1u,
        128u, 1u, 1u,
        0u, stream, pack_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    void *acq_args[4] = { &d_b_i8, &d_nibble_i16, &k, &n };
    cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_acquire_b,
        acq_grid, 1u, 1u,
        128u, 1u, 1u,
        0u, stream, acq_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    void *rd_args[6] = { &d_masks_u64, &d_nibble_i16, &d_out_i32, &m, &k, &n };
    cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_read_tiled,
        rd_grid, 1u, 1u,
        512u, 1u, 1u,
        0u, stream, rd_args, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_int8_direct_imul_dev(
    const char *ptx_path,
    uint64_t d_a_i8,
    uint64_t d_b_i8,
    uint64_t d_out_i32,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    uint64_t cuda_stream_handle
) {
    if (m == 0u || k == 0u || k > T4_INT8_I32_MAX_K || n == 0u ||
        d_a_i8 == 0ULL || d_b_i8 == 0ULL || d_out_i32 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t tiles_m = ((uint64_t)m + 63ULL) >> 6;
    uint64_t tiles_n = ((uint64_t)n + 63ULL) >> 6;
    uint64_t grid64 = tiles_m * tiles_n;
    if (grid64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t grid = (uint32_t)grid64;

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(ptx_path);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    void *args[6] = { &d_a_i8, &d_b_i8, &d_out_i32, &m, &k, &n };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_int8_direct_imul,
        grid, 1u, 1u,
        512u, 1u, 1u,
        0u, stream, args, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

/*
 * Unbounded-`K` Exact `INT64` Zero-Multiplier Signed-Byte GPU Contraction:
 * Slices arbitrary inner dimension `k` (including `k >= 131,072` where `INT32` overflows)
 * into `K_chunk <= 65,536` panels evaluated via the unmodified zero-mul `INT8` PTX kernels
 * (`0` data multiplications) and accumulated losslessly into `d_out_i64` (`[m, n]` of `int64_t`).
 */
T4_API int32_t t4_gpu_int8_zero_mul_wide_i64_dev(
    const char *ptx_path,
    uint64_t d_a_i8,
    uint64_t d_b_i8,
    uint64_t d_chunk_masks_u64,
    uint64_t d_chunk_nibble_i16,
    uint64_t d_chunk_out_i32,
    uint64_t d_out_i64,
    uint32_t m,
    uint32_t k,
    uint32_t n,
    uint64_t cuda_stream_handle
) {
    if (m == 0u || k == 0u || n == 0u || d_a_i8 == 0ULL || d_b_i8 == 0ULL ||
        d_chunk_masks_u64 == 0ULL || d_chunk_nibble_i16 == 0ULL ||
        d_chunk_out_i32 == 0ULL || d_out_i64 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t total_out64 = (uint64_t)m * (uint64_t)n;
    if (total_out64 > 0xFFFFFFFFULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t accum_grid64 = (total_out64 + 255ULL) / 256ULL;
    uint32_t max_chunk = (k < T4_INT8_WIDE_CHUNK_K) ? k : T4_INT8_WIDE_CHUNK_K;
    uint64_t max_g8 = ((uint64_t)max_chunk + 7ULL) >> 3;
    uint64_t max_g4 = ((uint64_t)max_chunk + 3ULL) >> 2;
    uint64_t pairs_n = ((uint64_t)n + 1ULL) >> 1;
    uint64_t tiles_m = ((uint64_t)m + 63ULL) >> 6;
    uint64_t tiles_n = ((uint64_t)n + 63ULL) >> 6;
    uint64_t rd_grid64 = tiles_m * tiles_n;
    if (((uint64_t)m * max_g8) > T4_CUDA_MAX_GRID_X * 128ULL ||
        (max_g4 * pairs_n) > T4_CUDA_MAX_GRID_X * 128ULL ||
        rd_grid64 > T4_CUDA_MAX_GRID_X ||
        accum_grid64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t rd_grid = (uint32_t)rd_grid64;
    uint32_t accum_grid = (uint32_t)accum_grid64;
    uint32_t out_len = (uint32_t)total_out64;

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(ptx_path);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }

    for (uint32_t k_off = 0u; k_off < k; k_off += T4_INT8_WIDE_CHUNK_K) {
        uint32_t rem = k - k_off;
        uint32_t k_chunk = (rem > T4_INT8_WIDE_CHUNK_K) ? T4_INT8_WIDE_CHUNK_K : rem;
        uint64_t g8 = ((uint64_t)k_chunk + 7ULL) >> 3;
        uint32_t pack_grid = (uint32_t)((((uint64_t)m * g8) + 127ULL) / 128ULL);
        void *pack_args[6] = { &d_a_i8, &d_chunk_masks_u64, &m, &k_chunk, &k, &k_off };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_int8_pack_a_strided,
            pack_grid, 1u, 1u,
            128u, 1u, 1u,
            0u, stream, pack_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }

        uint64_t g4 = ((uint64_t)k_chunk + 3ULL) >> 2;
        uint32_t acq_grid = (uint32_t)(((g4 * pairs_n) + 127ULL) / 128ULL);
        uint64_t d_b_slice = d_b_i8 + (uint64_t)k_off * (uint64_t)n;
        void *acq_args[4] = { &d_b_slice, &d_chunk_nibble_i16, &k_chunk, &n };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_int8_acquire_b,
            acq_grid, 1u, 1u,
            128u, 1u, 1u,
            0u, stream, acq_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }

        void *rd_args[6] = { &d_chunk_masks_u64, &d_chunk_nibble_i16, &d_chunk_out_i32, &m, &k_chunk, &n };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_int8_read_tiled,
            rd_grid, 1u, 1u,
            512u, 1u, 1u,
            0u, stream, rd_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }

        uint32_t clear_first = (k_off == 0u) ? 1u : 0u;
        void *acc_args[4] = { &d_chunk_out_i32, &d_out_i64, &out_len, &clear_first };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_int8_accum_i64,
            accum_grid, 1u, 1u,
            256u, 1u, 1u,
            0u, stream, acc_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }
    }

    t4_mutex_unlock(&g_cuda.ws_cs);
    return T4_OK;
}

/* =========================================================================
 * 4. Engine I (`F_5^d` Pruned Radix-5 Incidence `Z = R * B` + `k`-Tap / 4-Term Hybrid)
 *    Exact `INT64` CUDA PTX Upload & Zero-Spill Launchers (`SM 7.0+`)
 * ========================================================================= */

typedef struct T4GpuIncidencePlan {
    uint32_t    dimension;
    uint32_t    n_cols;
    uint32_t    q_slice;
    uint32_t    m_rows;
    uint32_t    has_u;
    uint32_t    has_v;
    uint32_t    has_incidence;
    uint32_t    has_e;
    uint32_t    all_params_fit_i64;
    uint32_t    max_row_bound_bits;
    uint32_t    v_nnz;
    uint32_t    c_nnz;
    uint32_t    e_nnz;
    int64_t     c_denom;
    uint64_t    fast_b_bound;
    uint64_t    i32_b_bound;
    uint64_t    vram_bytes;
    uint32_t    stage_id_off[8];
    CUdeviceptr d_stage_row_idx;
    CUdeviceptr d_rep_prev;
    CUdeviceptr d_rep_top;
    CUdeviceptr d_u_vec;
    CUdeviceptr d_v_cols;
    CUdeviceptr d_v_vals;
    CUdeviceptr d_c_row_ptr;
    CUdeviceptr d_c_col_idx;
    CUdeviceptr d_c_values;
    CUdeviceptr d_e_row_ptr;
    CUdeviceptr d_e_col_idx;
    CUdeviceptr d_e_values;
} T4GpuIncidencePlan;

static uint32_t bitlen_u64_host(uint64_t x) {
    uint32_t bits = 0u;
    while (x != 0ULL) {
        bits++;
        x >>= 1;
    }
    return bits;
}

static uint32_t choose_incidence_gpu_panel_wp(uint32_t n_cols, uint32_t p_cols) {
    uint32_t cap = (n_cols >= 78125u) ? 64u
        : ((n_cols >= 15625u) ? 256u
        : ((n_cols >= 3125u) ? 1024u : 4096u));
    return (p_cols < cap) ? p_cols : cap;
}

static int32_t ensure_inc_workspace_locked(size_t req_bytes) {
    if (req_bytes < 4096u) req_bytes = 4096u;
    if (g_cuda.ws_inc_bytes < req_bytes) {
        if (g_cuda.ws_inc_buf != 0ULL) {
            sync_last_stream_or_ctx_locked();
            g_cuda.cuMemFree(g_cuda.ws_inc_buf);
            g_cuda.ws_inc_buf = 0ULL;
            g_cuda.ws_inc_bytes = 0u;
        }
        CUresult cr = g_cuda.cuMemAlloc(&g_cuda.ws_inc_buf, req_bytes);
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
        g_cuda.ws_inc_bytes = req_bytes;
    }
    return T4_OK;
}

static int32_t certify_device_max_abs_i64_locked(
    uint64_t d_b_i64,
    uint64_t total_elems,
    CUstream stream,
    uint64_t *out_max_b
) {
    if (total_elems == 0ULL) {
        *out_max_b = 0ULL;
        return T4_OK;
    }
    if (g_cuda.ws_inc_max_buf == 0ULL) {
        CUresult ca = g_cuda.cuMemAlloc(&g_cuda.ws_inc_max_buf, 256u * sizeof(uint64_t));
        if (ca != 0) {
            g_cuda.last_err = ca;
            return T4_ERR_CUDA;
        }
    }
    uint64_t blocks64 = (total_elems + 4095ULL) / 4096ULL;
    if (blocks64 < 1ULL) blocks64 = 1ULL;
    if (blocks64 > 256ULL) blocks64 = 256ULL;
    uint32_t num_blocks = (uint32_t)blocks64;

    void *args[3] = { &d_b_i64, &total_elems, &g_cuda.ws_inc_max_buf };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_inc_max_abs,
        num_blocks, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    if (stream != NULL && g_cuda.cuStreamSynchronize) {
        cr = g_cuda.cuStreamSynchronize(stream);
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
    }
    uint64_t host_max[256];
    cr = g_cuda.cuMemcpyDtoH(host_max, g_cuda.ws_inc_max_buf, (size_t)num_blocks * sizeof(uint64_t));
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    uint64_t mx = 0ULL;
    for (uint32_t i = 0u; i < num_blocks; i++) {
        if (host_max[i] > mx) mx = host_max[i];
    }
    *out_max_b = mx;
    return T4_OK;
}

static int32_t launch_incidence_radix5_panel_locked(
    uint32_t dim,
    uint32_t q_slice,
    CUdeviceptr d_rep_prev,
    CUdeviceptr d_rep_top,
    uint64_t d_b_i64,
    uint32_t p_total,
    uint32_t col_off,
    uint32_t wp,
    CUdeviceptr d_cur_slots,
    CUdeviceptr d_nxt_slots,
    CUdeviceptr d_z_dst,
    uint32_t z_ld,
    uint32_t z_col_off,
    CUstream stream
) {
    if (dim == 1u) {
        uint32_t grid = (wp + 127u) / 128u;
        if (grid == 0u) grid = 1u;
        void *args[7] = { &d_b_i64, &p_total, &col_off, &wp, &d_z_dst, &z_ld, &z_col_off };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_inc_z_d1,
            grid, 1u, 1u,
            128u, 1u, 1u,
            0u, stream, args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
        return T4_OK;
    }

    uint64_t q_wp = (uint64_t)q_slice * (uint64_t)wp;
    uint64_t grid64 = (q_wp + 255ULL) / 256ULL;
    if (grid64 == 0ULL || grid64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t grid = (uint32_t)grid64;

    void *s0_args[6] = { &d_b_i64, &p_total, &col_off, &wp, &q_slice, &d_cur_slots };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_inc_stage0,
        grid, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, s0_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }

    CUdeviceptr cur = d_cur_slots;
    CUdeviceptr nxt = d_nxt_slots;
    uint32_t stride = 5u;
    for (uint32_t stg = 1u; stg + 1u < dim; stg++) {
        void *st_args[5] = { &cur, &nxt, &q_slice, &stride, &wp };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_inc_stage,
            grid, 1u, 1u,
            256u, 1u, 1u,
            0u, stream, st_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
        CUdeviceptr tmp = cur;
        cur = nxt;
        nxt = tmp;
        stride *= 5u;
    }

    void *fin_args[8] = {
        &cur, &d_z_dst, &z_ld, &z_col_off, &d_rep_prev, &d_rep_top, &q_slice, &wp
    };
    cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_inc_final_z,
        grid, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, fin_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

static int32_t launch_incidence_proj_prefix_panel_locked(
    uint32_t dim,
    uint32_t n_cols,
    const uint32_t stage_id_off[8],
    CUdeviceptr d_stage_row_idx,
    int use_i32,
    uint64_t d_b_i64,
    uint32_t p_total,
    uint32_t col_off,
    uint32_t wp,
    CUdeviceptr d_work_a,
    CUdeviceptr d_work_b,
    CUdeviceptr d_z_dst,
    uint32_t z_ld,
    uint32_t z_col_off,
    CUstream stream
) {
    if (dim == 1u) {
        uint32_t grid = (wp + 127u) / 128u;
        if (grid == 0u) grid = 1u;
        void *args[7] = { &d_b_i64, &p_total, &col_off, &wp, &d_z_dst, &z_ld, &z_col_off };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_inc_z_d1,
            grid, 1u, 1u,
            128u, 1u, 1u,
            0u, stream, args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
        return T4_OK;
    }

    uint32_t tails0 = n_cols / 5u;
    uint64_t t0_tot = (uint64_t)tails0 * (uint64_t)wp;
    uint64_t g0_64 = (t0_tot + 255ULL) / 256ULL;
    if (g0_64 == 0ULL || g0_64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t grid0 = (uint32_t)g0_64;
    void *s0_args[6] = { &d_b_i64, &p_total, &col_off, &wp, &tails0, &d_work_a };
    CUresult cr = g_cuda.cuLaunchKernel(
        use_i32 ? g_cuda.fn_inc_pp_s0_i32 : g_cuda.fn_inc_pp_s0_i64,
        grid0, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, s0_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }

    uint32_t span = 5u;
    for (uint32_t stg = 1u; stg + 1u < dim; stg++) {
        uint32_t groups = (span - 1u) / 4u;
        uint32_t tails = n_cols / (5u * span);
        CUdeviceptr cur = ((stg & 1u) != 0u) ? d_work_a : d_work_b;
        CUdeviceptr dest = ((stg & 1u) != 0u) ? d_work_b : d_work_a;
        CUdeviceptr d_stg_tbl = d_stage_row_idx
            + (CUdeviceptr)((size_t)stage_id_off[stg] * 5u * sizeof(uint32_t));
        uint64_t st_tot = (uint64_t)tails * (uint64_t)(1u + groups) * (uint64_t)wp;
        uint64_t gs_64 = (st_tot + 255ULL) / 256ULL;
        if (gs_64 == 0ULL || gs_64 > T4_CUDA_MAX_GRID_X) {
            return T4_ERR_BAD_ARGUMENT;
        }
        uint32_t gs = (uint32_t)gs_64;
        void *st_args[7] = { &cur, &dest, &d_stg_tbl, &tails, &groups, &span, &wp };
        cr = g_cuda.cuLaunchKernel(
            use_i32 ? g_cuda.fn_inc_pp_stg_i32 : g_cuda.fn_inc_pp_stg_i64,
            gs, 1u, 1u,
            256u, 1u, 1u,
            0u, stream, st_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
        span *= 5u;
    }

    uint32_t fin_groups = (span - 1u) / 4u;
    CUdeviceptr fin_cur = (((dim - 1u) & 1u) != 0u) ? d_work_a : d_work_b;
    CUdeviceptr d_fin_tbl = d_stage_row_idx
        + (CUdeviceptr)((size_t)stage_id_off[dim - 1u] * 5u * sizeof(uint32_t));
    uint64_t fin_tot = (uint64_t)(1u + fin_groups) * (uint64_t)wp;
    uint64_t gf_64 = (fin_tot + 255ULL) / 256ULL;
    if (gf_64 == 0ULL || gf_64 > T4_CUDA_MAX_GRID_X) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t gf = (uint32_t)gf_64;
    void *fin_args[7] = {
        &fin_cur, &d_z_dst, &z_ld, &z_col_off, &d_fin_tbl, &fin_groups, &wp
    };
    cr = g_cuda.cuLaunchKernel(
        use_i32 ? g_cuda.fn_inc_pp_fin_i32 : g_cuda.fn_inc_pp_fin_i64,
        gf, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, fin_args, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

static int32_t alloc_and_upload_dev_slice_locked(
    CUdeviceptr *out_dptr,
    const void *host_ptr,
    size_t nbytes,
    uint64_t *accum_vram
) {
    *out_dptr = 0ULL;
    if (!host_ptr || nbytes == 0u) return T4_OK;
    CUresult cr = g_cuda.cuMemAlloc(out_dptr, nbytes);
    if (cr != 0) { g_cuda.last_err = cr; return T4_ERR_CUDA; }
    cr = g_cuda.cuMemcpyHtoD(*out_dptr, host_ptr, nbytes);
    if (cr != 0) {
        g_cuda.last_err = cr;
        g_cuda.cuMemFree(*out_dptr);
        *out_dptr = 0ULL;
        return T4_ERR_CUDA;
    }
    *accum_vram += (uint64_t)nbytes;
    return T4_OK;
}

T4_API void t4_gpu_incidence_plan_destroy(T4GpuIncidencePlan *gp) {
    if (!gp) return;
    if (g_cuda.loaded && g_cuda.cuMemFree) {
        if (gp->d_stage_row_idx) g_cuda.cuMemFree(gp->d_stage_row_idx);
        if (gp->d_rep_prev)      g_cuda.cuMemFree(gp->d_rep_prev);
        if (gp->d_rep_top)   g_cuda.cuMemFree(gp->d_rep_top);
        if (gp->d_u_vec)     g_cuda.cuMemFree(gp->d_u_vec);
        if (gp->d_v_cols)    g_cuda.cuMemFree(gp->d_v_cols);
        if (gp->d_v_vals)    g_cuda.cuMemFree(gp->d_v_vals);
        if (gp->d_c_row_ptr) g_cuda.cuMemFree(gp->d_c_row_ptr);
        if (gp->d_c_col_idx) g_cuda.cuMemFree(gp->d_c_col_idx);
        if (gp->d_c_values)  g_cuda.cuMemFree(gp->d_c_values);
        if (gp->d_e_row_ptr) g_cuda.cuMemFree(gp->d_e_row_ptr);
        if (gp->d_e_col_idx) g_cuda.cuMemFree(gp->d_e_col_idx);
        if (gp->d_e_values)  g_cuda.cuMemFree(gp->d_e_values);
    }
    free(gp);
}

T4_API uint64_t t4_gpu_incidence_plan_vram_bytes(const T4GpuIncidencePlan *gp) {
    return gp ? gp->vram_bytes : 0ULL;
}

T4_API int32_t t4_gpu_incidence_plan_upload(
    const IncidenceHybridPlan *cpu_plan,
    const char *ptx_path,
    T4GpuIncidencePlan **out_gpu_plan
) {
    if (!cpu_plan || !out_gpu_plan) return T4_ERR_BAD_ARGUMENT;
    *out_gpu_plan = NULL;

    IncidenceDeviceView view;
    if (rust_incidence_plan_get_device_view(cpu_plan, &view) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }
    if (view.all_params_fit_i64 == 0u) {
        return T4_ERR_OVERFLOW;
    }

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }

    T4GpuIncidencePlan *gp = (T4GpuIncidencePlan *)calloc(1u, sizeof(T4GpuIncidencePlan));
    if (!gp) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_ALLOCATION_FAILED;
    }
    gp->dimension = view.dimension;
    gp->n_cols = view.n_cols;
    gp->q_slice = view.q_slice;
    gp->m_rows = view.m_rows;
    gp->has_u = view.has_u;
    gp->has_v = view.has_v;
    gp->has_incidence = view.has_incidence;
    gp->has_e = view.has_e;
    gp->all_params_fit_i64 = view.all_params_fit_i64;
    gp->max_row_bound_bits = view.max_row_bound_bits;
    gp->v_nnz = view.v_nnz;
    gp->c_nnz = view.c_nnz;
    gp->e_nnz = view.e_nnz;
    gp->c_denom = view.c_denom;
    gp->fast_b_bound = view.fast_b_bound;
    gp->i32_b_bound = view.i32_b_bound;
    memcpy(gp->stage_id_off, view.stage_id_off, sizeof(gp->stage_id_off));

    int32_t rc = T4_OK;
    if (view.has_incidence && view.dimension >= 2u) {
        if (g_cuda.has_proj_prefix_ptx && view.dimension <= 7u && view.stage_row_idx_ptr != NULL) {
            size_t total_stg_groups = (size_t)view.stage_id_off[view.dimension];
            if (total_stg_groups > 0u) {
                rc = alloc_and_upload_dev_slice_locked(
                    &gp->d_stage_row_idx,
                    view.stage_row_idx_ptr,
                    total_stg_groups * 5u * sizeof(uint32_t),
                    &gp->vram_bytes
                );
            }
        } else {
            rc = alloc_and_upload_dev_slice_locked(
                &gp->d_rep_prev, view.rep_z_row_prev_ptr, (size_t)view.q_slice * sizeof(uint32_t), &gp->vram_bytes
            );
            if (rc == T4_OK) {
                rc = alloc_and_upload_dev_slice_locked(
                    &gp->d_rep_top, view.rep_z_row_top_ptr, (size_t)view.q_slice * sizeof(uint32_t), &gp->vram_bytes
                );
            }
        }
    }
    if (rc == T4_OK && view.has_u) {
        rc = alloc_and_upload_dev_slice_locked(
            &gp->d_u_vec, view.u_vec_ptr, (size_t)view.m_rows * sizeof(int64_t), &gp->vram_bytes
        );
    }
    if (rc == T4_OK && view.has_v && view.v_nnz > 0u) {
        rc = alloc_and_upload_dev_slice_locked(
            &gp->d_v_cols, view.v_cols_ptr, (size_t)view.v_nnz * sizeof(uint32_t), &gp->vram_bytes
        );
        if (rc == T4_OK) {
            rc = alloc_and_upload_dev_slice_locked(
                &gp->d_v_vals, view.v_vals_ptr, (size_t)view.v_nnz * sizeof(int64_t), &gp->vram_bytes
            );
        }
    }
    if (rc == T4_OK && view.has_incidence) {
        rc = alloc_and_upload_dev_slice_locked(
            &gp->d_c_row_ptr, view.c_row_ptr, ((size_t)view.m_rows + 1u) * sizeof(uint32_t), &gp->vram_bytes
        );
        if (rc == T4_OK && view.c_nnz > 0u) {
            rc = alloc_and_upload_dev_slice_locked(
                &gp->d_c_col_idx, view.c_col_idx, (size_t)view.c_nnz * sizeof(uint32_t), &gp->vram_bytes
            );
        }
        if (rc == T4_OK && view.c_nnz > 0u) {
            rc = alloc_and_upload_dev_slice_locked(
                &gp->d_c_values, view.c_values, (size_t)view.c_nnz * sizeof(int64_t), &gp->vram_bytes
            );
        }
    }
    if (rc == T4_OK && view.has_e) {
        rc = alloc_and_upload_dev_slice_locked(
            &gp->d_e_row_ptr, view.e_row_ptr, ((size_t)view.m_rows + 1u) * sizeof(uint32_t), &gp->vram_bytes
        );
        if (rc == T4_OK && view.e_nnz > 0u) {
            rc = alloc_and_upload_dev_slice_locked(
                &gp->d_e_col_idx, view.e_col_idx, (size_t)view.e_nnz * sizeof(uint32_t), &gp->vram_bytes
            );
        }
        if (rc == T4_OK && view.e_nnz > 0u) {
            rc = alloc_and_upload_dev_slice_locked(
                &gp->d_e_values, view.e_values, (size_t)view.e_nnz * sizeof(int64_t), &gp->vram_bytes
            );
        }
    }

    t4_mutex_unlock(&g_cuda.ws_cs);
    if (rc != T4_OK) {
        t4_gpu_incidence_plan_destroy(gp);
        return rc;
    }
    *out_gpu_plan = gp;
    return T4_OK;
}

T4_API int32_t t4_gpu_incidence_transform_z_dev(
    const IncidenceSource *cpu_src,
    const char *ptx_path,
    uint32_t p_cols,
    uint64_t d_b_i64,
    uint64_t d_z_out_i64,
    uint32_t certify_overflow,
    uint64_t cuda_stream_handle
) {
    if (!cpu_src || p_cols == 0u || d_b_i64 == 0ULL || d_z_out_i64 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    IncidenceSourceView sview;
    if (rust_incidence_source_get_view(cpu_src, &sview) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(ptx_path);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    order_workspace_across_streams_locked(stream);

    uint64_t max_b = UINT64_MAX;
    if (certify_overflow != 0u) {
        max_b = 0ULL;
        int32_t crc = certify_device_max_abs_i64_locked(
            d_b_i64, (uint64_t)sview.n_cols * (uint64_t)p_cols, stream, &max_b
        );
        if (crc != T4_OK) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return crc;
        }
        if (max_b > sview.fast_b_bound) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_OVERFLOW;
        }
    }

    uint32_t max_wp = choose_incidence_gpu_panel_wp(sview.n_cols, p_cols);
    int use_pp = (g_cuda.has_proj_prefix_ptx && sview.dimension <= 7u &&
                  (sview.dimension < 2u || sview.stage_row_idx_ptr != NULL)) ? 1 : 0;
    int use_i32 = (use_pp && certify_overflow != 0u && max_b <= sview.i32_b_bound) ? 1 : 0;

    if (use_pp) {
        size_t total_stg_groups = (sview.dimension >= 2u) ? (size_t)sview.stage_id_off[sview.dimension] : 0u;
        size_t tbl_bytes = (total_stg_groups > 0u)
            ? align_up_256(total_stg_groups * 5u * sizeof(uint32_t))
            : 0u;
        size_t elem_sz = use_i32 ? sizeof(int32_t) : sizeof(int64_t);
        size_t work_elems = ((size_t)sview.n_cols + ((size_t)sview.n_cols / 4u)) * (size_t)max_wp;
        size_t slots_bytes = (sview.dimension >= 2u) ? align_up_256(work_elems * elem_sz) : 0u;
        size_t need_nxt = (sview.dimension >= 3u) ? slots_bytes : 0u;
        size_t total_ws = tbl_bytes + slots_bytes + need_nxt;

        int32_t wrc = ensure_inc_workspace_locked(total_ws);
        if (wrc != T4_OK) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return wrc;
        }

        CUdeviceptr d_stg_tbl = g_cuda.ws_inc_buf;
        CUdeviceptr d_work_a = d_stg_tbl + (CUdeviceptr)tbl_bytes;
        CUdeviceptr d_work_b = d_work_a + (CUdeviceptr)slots_bytes;

        if (total_stg_groups > 0u) {
            size_t raw_tbl_bytes = total_stg_groups * 5u * sizeof(uint32_t);
            CUresult cr_t = g_cuda.cuMemcpyHtoDAsync
                ? g_cuda.cuMemcpyHtoDAsync(d_stg_tbl, sview.stage_row_idx_ptr, raw_tbl_bytes, stream)
                : g_cuda.cuMemcpyHtoD(d_stg_tbl, sview.stage_row_idx_ptr, raw_tbl_bytes);
            if (cr_t != 0) {
                g_cuda.last_err = cr_t;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        }

        for (uint32_t col_off = 0u; col_off < p_cols; col_off += max_wp) {
            uint32_t wp = ((p_cols - col_off) < max_wp) ? (p_cols - col_off) : max_wp;
            int32_t lrc = launch_incidence_proj_prefix_panel_locked(
                sview.dimension, sview.n_cols, sview.stage_id_off, d_stg_tbl, use_i32,
                d_b_i64, p_cols, col_off, wp, d_work_a, d_work_b,
                (CUdeviceptr)d_z_out_i64, p_cols, col_off, stream
            );
            if (lrc != T4_OK) {
                t4_mutex_unlock(&g_cuda.ws_cs);
                return lrc;
            }
        }
    } else {
        size_t rep_bytes = (sview.dimension >= 2u) ? align_up_256((size_t)sview.q_slice * sizeof(uint32_t)) : 0u;
        size_t slots_bytes = (sview.dimension >= 2u)
            ? align_up_256((size_t)sview.n_cols * 5u * (size_t)max_wp * sizeof(int64_t))
            : 0u;
        size_t need_nxt = (sview.dimension >= 3u) ? slots_bytes : 0u;
        size_t total_ws = 2u * rep_bytes + slots_bytes + need_nxt;

        int32_t wrc = ensure_inc_workspace_locked(total_ws);
        if (wrc != T4_OK) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return wrc;
        }

        CUdeviceptr d_rep_prev = g_cuda.ws_inc_buf;
        CUdeviceptr d_rep_top = d_rep_prev + (CUdeviceptr)rep_bytes;
        CUdeviceptr d_cur = d_rep_top + (CUdeviceptr)rep_bytes;
        CUdeviceptr d_nxt = d_cur + (CUdeviceptr)slots_bytes;

        if (sview.dimension >= 2u) {
            size_t q_bytes = (size_t)sview.q_slice * sizeof(uint32_t);
            CUresult cr1 = g_cuda.cuMemcpyHtoDAsync
                ? g_cuda.cuMemcpyHtoDAsync(d_rep_prev, sview.rep_z_row_prev_ptr, q_bytes, stream)
                : g_cuda.cuMemcpyHtoD(d_rep_prev, sview.rep_z_row_prev_ptr, q_bytes);
            CUresult cr2 = (cr1 == 0)
                ? (g_cuda.cuMemcpyHtoDAsync
                    ? g_cuda.cuMemcpyHtoDAsync(d_rep_top, sview.rep_z_row_top_ptr, q_bytes, stream)
                    : g_cuda.cuMemcpyHtoD(d_rep_top, sview.rep_z_row_top_ptr, q_bytes))
                : cr1;
            if (cr2 != 0) {
                g_cuda.last_err = cr2;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        }

        for (uint32_t col_off = 0u; col_off < p_cols; col_off += max_wp) {
            uint32_t wp = ((p_cols - col_off) < max_wp) ? (p_cols - col_off) : max_wp;
            int32_t lrc = launch_incidence_radix5_panel_locked(
                sview.dimension, sview.q_slice, d_rep_prev, d_rep_top,
                d_b_i64, p_cols, col_off, wp, d_cur, d_nxt,
                (CUdeviceptr)d_z_out_i64, p_cols, col_off, stream
            );
            if (lrc != T4_OK) {
                t4_mutex_unlock(&g_cuda.ws_cs);
                return lrc;
            }
        }
    }

    g_cuda.ws_last_stream = stream;
    g_cuda.ws_has_last_stream = 1;
    g_cuda.ws_event_recorded = 0;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return T4_OK;
}

T4_API int32_t t4_gpu_incidence_execute_dev(
    const T4GpuIncidencePlan *gp,
    uint32_t p_cols,
    uint64_t d_b_i64,
    uint64_t d_out_i64,
    uint32_t certify_overflow,
    uint64_t cuda_stream_handle
) {
    if (!gp || p_cols == 0u || d_b_i64 == 0ULL || d_out_i64 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(NULL);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    order_workspace_across_streams_locked(stream);

    uint64_t max_b = UINT64_MAX;
    if (certify_overflow != 0u) {
        max_b = 0ULL;
        int32_t crc = certify_device_max_abs_i64_locked(
            d_b_i64, (uint64_t)gp->n_cols * (uint64_t)p_cols, stream, &max_b
        );
        if (crc != T4_OK) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return crc;
        }
        if ((gp->has_incidence != 0u && max_b > gp->fast_b_bound) ||
            (max_b > 0ULL && (gp->max_row_bound_bits + bitlen_u64_host(max_b)) > 62u)) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_OVERFLOW;
        }
    }

    uint32_t max_wp = choose_incidence_gpu_panel_wp(gp->n_cols, p_cols);
    int use_pp = (g_cuda.has_proj_prefix_ptx && gp->dimension <= 7u &&
                  (gp->dimension < 2u || gp->d_stage_row_idx != 0ULL)) ? 1 : 0;
    int use_i32 = (use_pp && certify_overflow != 0u && max_b <= gp->i32_b_bound) ? 1 : 0;
    size_t elem_sz = use_i32 ? sizeof(int32_t) : sizeof(int64_t);
    size_t pp_work_elems = ((size_t)gp->n_cols + ((size_t)gp->n_cols / 4u)) * (size_t)max_wp;
    size_t slots_bytes = (gp->has_incidence != 0u && gp->dimension >= 2u)
        ? (use_pp
            ? align_up_256(pp_work_elems * elem_sz)
            : align_up_256((size_t)gp->n_cols * 5u * (size_t)max_wp * sizeof(int64_t)))
        : 0u;
    size_t nxt_bytes = (gp->has_incidence != 0u && gp->dimension >= 3u) ? slots_bytes : 0u;
    size_t z_bytes = (gp->has_incidence != 0u)
        ? align_up_256((size_t)gp->n_cols * (size_t)max_wp * sizeof(int64_t))
        : 0u;
    size_t vec_bytes = align_up_256((size_t)max_wp * sizeof(int64_t));
    size_t total_ws = slots_bytes + nxt_bytes + z_bytes + 2u * vec_bytes;

    int32_t wrc = ensure_inc_workspace_locked(total_ws);
    if (wrc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return wrc;
    }

    CUdeviceptr d_cur = g_cuda.ws_inc_buf;
    CUdeviceptr d_nxt = d_cur + (CUdeviceptr)slots_bytes;
    CUdeviceptr d_z_panel = d_nxt + (CUdeviceptr)nxt_bytes;
    CUdeviceptr d_sum_b = d_z_panel + (CUdeviceptr)z_bytes;
    CUdeviceptr d_vb = d_sum_b + (CUdeviceptr)vec_bytes;

    CUdeviceptr d_u_vec = gp->d_u_vec;
    CUdeviceptr d_v_cols = gp->d_v_cols;
    CUdeviceptr d_v_vals = gp->d_v_vals;
    CUdeviceptr d_c_rptr = gp->d_c_row_ptr;
    CUdeviceptr d_c_cidx = gp->d_c_col_idx;
    CUdeviceptr d_c_vals = gp->d_c_values;
    CUdeviceptr d_e_rptr = gp->d_e_row_ptr;
    CUdeviceptr d_e_cidx = gp->d_e_col_idx;
    CUdeviceptr d_e_vals = gp->d_e_values;

    int pure_ktap = (gp->has_incidence != 0u && gp->has_u == 0u && gp->has_v == 0u && gp->has_e == 0u);

    for (uint32_t col_off = 0u; col_off < p_cols; col_off += max_wp) {
        uint32_t wp = ((p_cols - col_off) < max_wp) ? (p_cols - col_off) : max_wp;
        if (gp->has_incidence != 0u) {
            int32_t lrc = use_pp
                ? launch_incidence_proj_prefix_panel_locked(
                    gp->dimension, gp->n_cols, gp->stage_id_off, gp->d_stage_row_idx, use_i32,
                    d_b_i64, p_cols, col_off, wp, d_cur, d_nxt,
                    d_z_panel, wp, 0u, stream
                )
                : launch_incidence_radix5_panel_locked(
                    gp->dimension, gp->q_slice, gp->d_rep_prev, gp->d_rep_top,
                    d_b_i64, p_cols, col_off, wp, d_cur, d_nxt,
                    d_z_panel, wp, 0u, stream
                );
            if (lrc != T4_OK) {
                t4_mutex_unlock(&g_cuda.ws_cs);
                return lrc;
            }
        }

        uint64_t out_elems = (uint64_t)gp->m_rows * (uint64_t)wp;
        uint64_t g64 = (out_elems + 255ULL) / 256ULL;
        if (g64 == 0ULL || g64 > T4_CUDA_MAX_GRID_X) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_BAD_ARGUMENT;
        }
        uint32_t out_grid = (uint32_t)g64;

        if (pure_ktap) {
            int64_t c_denom = gp->c_denom;
            uint32_t m_rows = gp->m_rows;
            void *kargs[10] = {
                &d_z_panel, &wp, &m_rows,
                &d_c_rptr, &d_c_cidx, &d_c_vals, &c_denom,
                &d_out_i64, &p_cols, &col_off
            };
            CUresult cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_inc_ktap_gather,
                out_grid, 1u, 1u,
                256u, 1u, 1u,
                0u, stream, kargs, NULL
            );
            if (cr != 0) {
                g_cuda.last_err = cr;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        } else {
            uint32_t need_col_sum = (gp->has_u != 0u && gp->has_incidence == 0u) ? 1u : 0u;
            if (need_col_sum != 0u || gp->has_v != 0u) {
                uint32_t vgrid = (wp + 127u) / 128u;
                if (vgrid == 0u) vgrid = 1u;
                uint32_t n_cols = gp->n_cols;
                uint32_t v_nnz = gp->v_nnz;
                void *vargs[11] = {
                    &d_b_i64, &p_cols, &col_off, &wp, &n_cols,
                    &need_col_sum, &d_sum_b,
                    &v_nnz, &d_v_cols, &d_v_vals, &d_vb
                };
                CUresult crv = g_cuda.cuLaunchKernel(
                    g_cuda.fn_inc_col_vdot,
                    vgrid, 1u, 1u,
                    128u, 1u, 1u,
                    0u, stream, vargs, NULL
                );
                if (crv != 0) {
                    g_cuda.last_err = crv;
                    t4_mutex_unlock(&g_cuda.ws_cs);
                    return T4_ERR_CUDA;
                }
            }
            CUdeviceptr d_sum_eff = (gp->has_incidence != 0u) ? d_z_panel : d_sum_b;
            uint32_t m_rows = gp->m_rows;
            uint32_t has_u = gp->has_u;
            uint32_t has_v = gp->has_v;
            uint32_t has_inc = gp->has_incidence;
            uint32_t has_e = gp->has_e;
            int64_t c_denom = gp->c_denom;
            void *hargs[22] = {
                &d_b_i64, &p_cols, &d_z_panel, &d_sum_eff, &d_vb,
                &wp, &m_rows, &has_u, &has_v, &has_inc, &has_e,
                &d_u_vec,
                &d_c_rptr, &d_c_cidx, &d_c_vals, &c_denom,
                &d_e_rptr, &d_e_cidx, &d_e_vals,
                &d_out_i64, &p_cols, &col_off
            };
            CUresult crh = g_cuda.cuLaunchKernel(
                g_cuda.fn_inc_hybrid_gather,
                out_grid, 1u, 1u,
                256u, 1u, 1u,
                0u, stream, hargs, NULL
            );
            if (crh != 0) {
                g_cuda.last_err = crh;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        }
    }

    g_cuda.ws_last_stream = stream;
    g_cuda.ws_has_last_stream = 1;
    g_cuda.ws_event_recorded = 0;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return T4_OK;
}

T4_API int32_t t4_gpu_incidence_execute_with_z_dev(
    const T4GpuIncidencePlan *gp,
    uint32_t p_cols,
    uint64_t d_b_i64,
    uint64_t d_z_full_i64,
    uint64_t max_b_certified,
    uint64_t d_out_i64,
    uint32_t certify_overflow,
    uint64_t cuda_stream_handle
) {
    if (!gp || p_cols == 0u || d_b_i64 == 0ULL || d_z_full_i64 == 0ULL || d_out_i64 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(NULL);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    if (!g_cuda.has_proj_prefix_ptx) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return t4_gpu_incidence_execute_dev(
            gp, p_cols, d_b_i64, d_out_i64, certify_overflow, cuda_stream_handle
        );
    }
    order_workspace_across_streams_locked(stream);

    if (certify_overflow != 0u) {
        uint64_t max_b = max_b_certified;
        if (max_b == UINT64_MAX) {
            int32_t crc = certify_device_max_abs_i64_locked(
                d_b_i64, (uint64_t)gp->n_cols * (uint64_t)p_cols, stream, &max_b
            );
            if (crc != T4_OK) {
                t4_mutex_unlock(&g_cuda.ws_cs);
                return crc;
            }
        }
        if ((gp->has_incidence != 0u && max_b > gp->fast_b_bound) ||
            (max_b > 0ULL && (gp->max_row_bound_bits + bitlen_u64_host(max_b)) > 62u)) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_OVERFLOW;
        }
    }

    uint64_t out_elems = (uint64_t)gp->m_rows * (uint64_t)p_cols;
    uint64_t g64 = (out_elems + 255ULL) / 256ULL;
    if (g64 == 0ULL || g64 > T4_CUDA_MAX_GRID_X) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t out_grid = (uint32_t)g64;

    CUdeviceptr d_u_vec = gp->d_u_vec;
    CUdeviceptr d_v_cols = gp->d_v_cols;
    CUdeviceptr d_v_vals = gp->d_v_vals;
    CUdeviceptr d_c_rptr = gp->d_c_row_ptr;
    CUdeviceptr d_c_cidx = gp->d_c_col_idx;
    CUdeviceptr d_c_vals = gp->d_c_values;
    CUdeviceptr d_e_rptr = gp->d_e_row_ptr;
    CUdeviceptr d_e_cidx = gp->d_e_col_idx;
    CUdeviceptr d_e_vals = gp->d_e_values;
    CUdeviceptr d_z = (CUdeviceptr)d_z_full_i64;

    int pure_ktap = (gp->has_incidence != 0u && gp->has_u == 0u && gp->has_v == 0u && gp->has_e == 0u);
    if (pure_ktap) {
        int64_t c_denom = gp->c_denom;
        uint32_t m_rows = gp->m_rows;
        void *kargs[10] = {
            &d_z, &p_cols, &p_cols, &m_rows,
            &d_c_rptr, &d_c_cidx, &d_c_vals, &c_denom,
            &d_out_i64, &p_cols
        };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_inc_ktap_gather_strided,
            out_grid, 1u, 1u,
            256u, 1u, 1u,
            0u, stream, kargs, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }
    } else {
        size_t vec_bytes = align_up_256((size_t)p_cols * sizeof(int64_t));
        int32_t wrc = ensure_inc_workspace_locked(vec_bytes);
        if (wrc != T4_OK) {
            t4_mutex_unlock(&g_cuda.ws_cs);
            return wrc;
        }
        CUdeviceptr d_vb = g_cuda.ws_inc_buf;
        if (gp->has_v != 0u) {
            uint32_t vgrid = (p_cols + 127u) / 128u;
            if (vgrid == 0u) vgrid = 1u;
            uint32_t col_zero = 0u;
            uint32_t need_sum_zero = 0u;
            CUdeviceptr d_null = 0ULL;
            uint32_t n_cols = gp->n_cols;
            uint32_t v_nnz = gp->v_nnz;
            void *vargs[11] = {
                &d_b_i64, &p_cols, &col_zero, &p_cols, &n_cols,
                &need_sum_zero, &d_null,
                &v_nnz, &d_v_cols, &d_v_vals, &d_vb
            };
            CUresult crv = g_cuda.cuLaunchKernel(
                g_cuda.fn_inc_col_vdot,
                vgrid, 1u, 1u,
                128u, 1u, 1u,
                0u, stream, vargs, NULL
            );
            if (crv != 0) {
                g_cuda.last_err = crv;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        }
        /* Row 0 of `d_z_full_i64` is already `1^T B` across all `p_cols`! */
        uint32_t m_rows = gp->m_rows;
        uint32_t has_u = gp->has_u;
        uint32_t has_v = gp->has_v;
        uint32_t has_inc = gp->has_incidence;
        uint32_t has_e = gp->has_e;
        int64_t c_denom = gp->c_denom;
        void *hargs[22] = {
            &d_b_i64, &p_cols, &d_z, &p_cols, &d_z, &d_vb,
            &p_cols, &m_rows, &has_u, &has_v, &has_inc, &has_e,
            &d_u_vec,
            &d_c_rptr, &d_c_cidx, &d_c_vals, &c_denom,
            &d_e_rptr, &d_e_cidx, &d_e_vals,
            &d_out_i64, &p_cols
        };
        CUresult crh = g_cuda.cuLaunchKernel(
            g_cuda.fn_inc_hybrid_gather_strided,
            out_grid, 1u, 1u,
            256u, 1u, 1u,
            0u, stream, hargs, NULL
        );
        if (crh != 0) {
            g_cuda.last_err = crh;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }
    }

    g_cuda.ws_last_stream = stream;
    g_cuda.ws_has_last_stream = 1;
    g_cuda.ws_event_recorded = 0;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return T4_OK;
}

/* =========================================================================
 * 5. Lossless 12-Bit `.shared`-SRAM Exact BF16 Codebook GPU Resident Engine
 * ========================================================================= */

typedef struct Cb12GpuPlan {
    uint32_t    m_rows;
    uint32_t    k_cols;
    uint32_t    num_steps;
    uint32_t    tail_nnz;
    uint32_t    has_bias;
    uint64_t    vram_bytes;
    CUdeviceptr d_codebook_u16;
    CUdeviceptr d_packed_u32;
    CUdeviceptr d_tail_row_ptr;
    CUdeviceptr d_tail_col_u32;
    CUdeviceptr d_tail_val_u16;
    CUdeviceptr d_bias_u16;
} Cb12GpuPlan;

T4_API void t4_gpu_cb12_plan_destroy(Cb12GpuPlan *gp) {
    if (!gp) return;
    if (g_cuda.loaded && g_cuda.cuMemFree) {
        if (gp->d_codebook_u16) g_cuda.cuMemFree(gp->d_codebook_u16);
        if (gp->d_packed_u32)   g_cuda.cuMemFree(gp->d_packed_u32);
        if (gp->d_tail_row_ptr) g_cuda.cuMemFree(gp->d_tail_row_ptr);
        if (gp->d_tail_col_u32) g_cuda.cuMemFree(gp->d_tail_col_u32);
        if (gp->d_tail_val_u16) g_cuda.cuMemFree(gp->d_tail_val_u16);
        if (gp->d_bias_u16)     g_cuda.cuMemFree(gp->d_bias_u16);
    }
    free(gp);
}

T4_API uint64_t t4_gpu_cb12_plan_vram_bytes(const Cb12GpuPlan *gp) {
    return gp ? gp->vram_bytes : 0ULL;
}

T4_API uint64_t t4_gpu_cb12_plan_bias_devptr(const Cb12GpuPlan *gp) {
    return (gp && gp->has_bias) ? (uint64_t)gp->d_bias_u16 : 0ULL;
}

T4_API int32_t t4_gpu_cb12_plan_upload(
    const Cb12Plan *cpu_plan,
    const char *ptx_path,
    Cb12GpuPlan **out_gp
) {
    if (!cpu_plan || !out_gp) return T4_ERR_BAD_ARGUMENT;
    *out_gp = NULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (st != T4_OK) return st;

    Cb12DeviceView vw;
    if (rust_cb12_plan_get_device_view(cpu_plan, &vw) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }

    Cb12GpuPlan *gp = (Cb12GpuPlan *)calloc(1u, sizeof(Cb12GpuPlan));
    if (!gp) return T4_ERR_ALLOCATION_FAILED;
    gp->m_rows = vw.m_rows;
    gp->k_cols = vw.k_cols;
    gp->num_steps = vw.num_steps;
    gp->tail_nnz = vw.tail_nnz;
    gp->has_bias = vw.has_bias;

    size_t cb_bytes = 4096u * sizeof(uint16_t);
    size_t stripes_bytes = (size_t)(vw.packed_stripes_len_u32 > 0ULL ? vw.packed_stripes_len_u32 : 1ULL) * sizeof(uint32_t);
    size_t trp_bytes = ((size_t)vw.m_rows + 1u) * sizeof(uint32_t);
    size_t tcol_bytes = (size_t)(vw.tail_nnz > 0u ? vw.tail_nnz : 1u) * sizeof(uint32_t);
    size_t tval_bytes = (size_t)(vw.tail_nnz > 0u ? vw.tail_nnz : 1u) * sizeof(uint16_t);
    size_t bias_bytes = vw.has_bias ? ((size_t)vw.m_rows * sizeof(uint16_t)) : 0u;

    CUresult cr = g_cuda.cuMemAlloc(&gp->d_codebook_u16, cb_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemcpyHtoD(gp->d_codebook_u16, vw.codebook_u16_ptr, cb_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }

    cr = g_cuda.cuMemAlloc(&gp->d_packed_u32, stripes_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.packed_stripes_len_u32 > 0ULL) {
        cr = g_cuda.cuMemcpyHtoD(gp->d_packed_u32, vw.packed_stripes_u32_ptr, stripes_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    cr = g_cuda.cuMemAlloc(&gp->d_tail_row_ptr, trp_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemcpyHtoD(gp->d_tail_row_ptr, vw.tail_row_ptr, trp_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }

    cr = g_cuda.cuMemAlloc(&gp->d_tail_col_u32, tcol_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemAlloc(&gp->d_tail_val_u16, tval_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.tail_nnz > 0u) {
        cr = g_cuda.cuMemcpyHtoD(gp->d_tail_col_u32, vw.tail_col_u32_ptr, (size_t)vw.tail_nnz * sizeof(uint32_t));
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
        cr = g_cuda.cuMemcpyHtoD(gp->d_tail_val_u16, vw.tail_val_u16_ptr, (size_t)vw.tail_nnz * sizeof(uint16_t));
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    if (vw.has_bias) {
        cr = g_cuda.cuMemAlloc(&gp->d_bias_u16, bias_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
        cr = g_cuda.cuMemcpyHtoD(gp->d_bias_u16, vw.bias_u16_ptr, bias_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb12_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    gp->vram_bytes = (uint64_t)cb_bytes + (uint64_t)stripes_bytes + (uint64_t)trp_bytes
        + (uint64_t)((size_t)vw.tail_nnz * 6u) + (uint64_t)bias_bytes;
    *out_gp = gp;
    return T4_OK;
}

T4_API int32_t t4_gpu_cb12_gemv_dev(
    const Cb12GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp || num_drives == 0u || num_drives > 4u || d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUstream stream = (CUstream)(uintptr_t)stream_handle;
    uint32_t rows_per_cta = (num_drives == 1u) ? ((gp->m_rows >= 3072u) ? 32u : 16u) : 8u;
    uint32_t grid_x = (gp->m_rows + rows_per_cta - 1u) / rows_per_cta;
    if (grid_x == 0u) grid_x = 1u;

    CUdeviceptr d_cb = gp->d_codebook_u16;
    CUdeviceptr d_st = gp->d_packed_u32;
    CUdeviceptr d_trp = gp->d_tail_row_ptr;
    CUdeviceptr d_tcol = gp->d_tail_col_u32;
    CUdeviceptr d_tval = gp->d_tail_val_u16;
    CUdeviceptr d_bias = gp->d_bias_u16;
    CUdeviceptr d_x = (CUdeviceptr)d_x_bf16;
    CUdeviceptr d_out = (CUdeviceptr)d_out_bf16;
    uint32_t m_rows = gp->m_rows;
    uint32_t k_cols = gp->k_cols;
    uint32_t num_steps = gp->num_steps;
    uint32_t has_bias = gp->has_bias;

    void *kargs[13] = {
        &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
        &d_x, &d_out,
        &m_rows, &k_cols, &num_steps, &num_drives, &has_bias
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_cb12_gemv,
        grid_x, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_cb12_unpack_dev(
    const Cb12GpuPlan *gp,
    uint64_t d_out_w_bf16,
    uint64_t stream_handle
) {
    if (!gp || d_out_w_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUstream stream = (CUstream)(uintptr_t)stream_handle;
    uint32_t grid_x = (gp->m_rows + 7u) / 8u;
    if (grid_x == 0u) grid_x = 1u;

    CUdeviceptr d_cb = gp->d_codebook_u16;
    CUdeviceptr d_st = gp->d_packed_u32;
    CUdeviceptr d_trp = gp->d_tail_row_ptr;
    CUdeviceptr d_tcol = gp->d_tail_col_u32;
    CUdeviceptr d_tval = gp->d_tail_val_u16;
    CUdeviceptr d_out = (CUdeviceptr)d_out_w_bf16;
    uint32_t m_rows = gp->m_rows;
    uint32_t k_cols = gp->k_cols;
    uint32_t num_steps = gp->num_steps;

    void *kargs[9] = {
        &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_out,
        &m_rows, &k_cols, &num_steps
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_cb12_unpack,
        grid_x, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_cb12_unpack_rows_dev(
    const Cb12GpuPlan *gp,
    uint32_t row_start,
    uint32_t row_count,
    uint64_t d_out_w_bf16,
    uint64_t stream_handle
) {
    if (!gp || row_start > gp->m_rows || row_count > (gp->m_rows - row_start)) {
        return T4_ERR_BAD_ARGUMENT;
    }
    if (row_count == 0u) {
        return T4_OK;
    }
    if (d_out_w_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUstream stream = (CUstream)(uintptr_t)stream_handle;
    uint32_t grid_x = (row_count + 7u) / 8u;
    if (grid_x == 0u) grid_x = 1u;

    CUdeviceptr d_cb = gp->d_codebook_u16;
    CUdeviceptr d_st = gp->d_packed_u32
        + (CUdeviceptr)((uint64_t)row_start * (uint64_t)gp->num_steps * 96ULL * sizeof(uint32_t));
    CUdeviceptr d_trp = gp->d_tail_row_ptr
        + (CUdeviceptr)((uint64_t)row_start * sizeof(uint32_t));
    CUdeviceptr d_tcol = gp->d_tail_col_u32;
    CUdeviceptr d_tval = gp->d_tail_val_u16;
    CUdeviceptr d_out = (CUdeviceptr)d_out_w_bf16;
    uint32_t m_rows = row_count;
    uint32_t k_cols = gp->k_cols;
    uint32_t num_steps = gp->num_steps;

    void *kargs[9] = {
        &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_out,
        &m_rows, &k_cols, &num_steps
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_cb12_unpack,
        grid_x, 1u, 1u,
        256u, 1u, 1u,
        0u, stream, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

#include <limits.h>

/* Guarded declaration matching `src/cb10_core.rs` (`Cb10Plan` / `Cb10DeviceView`) */
#ifndef T4_CB10_DEVICE_VIEW_DECLARED
#define T4_CB10_DEVICE_VIEW_DECLARED
typedef struct Cb10Plan Cb10Plan;

typedef struct Cb10DeviceView {
    uint32_t        m_rows;
    uint32_t        k_cols;
    uint32_t        num_steps;
    uint32_t        scheme_bits;
    uint32_t        codebook_capacity;
    uint32_t        stripe_words_per_step;
    uint32_t        tail_nnz;
    uint32_t        tail_cols_is_u16;
    uint32_t        has_bias;
    uint32_t        pad0;
    uint64_t        packed_stripes_len_u32;
    const uint16_t *mag_codebook_u16_ptr;
    const uint32_t *packed_stripes_u32_ptr;
    const uint32_t *tail_row_ptr;
    const uint16_t *tail_col_u16_ptr;
    const uint32_t *tail_col_u32_ptr;
    const uint16_t *tail_val_u16_ptr;
    const uint16_t *bias_u16_ptr;
} Cb10DeviceView;

extern int32_t rust_cb10_plan_get_device_view(const Cb10Plan *plan, Cb10DeviceView *out_view);
#endif /* T4_CB10_DEVICE_VIEW_DECLARED */

/* ---------------- Dynamic CUDA Stream / Memory / UUID & NVML Bindings ---------------- */

typedef struct CUuuid_st {
    uint8_t bytes[16];
} CUuuid;

typedef CUresult (CUDA_CB *pfn_cuStreamCreate)(CUstream *, unsigned int);
typedef CUresult (CUDA_CB *pfn_cuStreamDestroy)(CUstream);
typedef CUresult (CUDA_CB *pfn_cuMemGetInfo)(size_t *, size_t *);
typedef CUresult (CUDA_CB *pfn_cuDeviceGetUuid)(CUuuid *, CUdevice);

typedef struct NvmlMemoryInfoC {
    uint64_t total;
    uint64_t free;
    uint64_t used;
} NvmlMemoryInfoC;

typedef int (CUDA_CB *pfn_nvmlInit_v2)(void);
typedef int (CUDA_CB *pfn_nvmlDeviceGetHandleByUUID)(const char *, void **);
typedef int (CUDA_CB *pfn_nvmlDeviceGetHandleByIndex_v2)(unsigned int, void **);
typedef int (CUDA_CB *pfn_nvmlDeviceGetMemoryInfo)(void *, NvmlMemoryInfoC *);

typedef struct CbStreamDriverExt {
    int                                bound;
    pfn_cuStreamCreate                 cuStreamCreate;
    pfn_cuStreamDestroy                cuStreamDestroy;
    pfn_cuMemGetInfo                   cuMemGetInfo;
    pfn_cuDeviceGetUuid                cuDeviceGetUuid;

    int                                nvml_tried;
    int                                nvml_ready;
    t4_dl_t                            nvml_dll;
    pfn_nvmlInit_v2                    nvmlInit_v2;
    pfn_nvmlDeviceGetHandleByUUID      nvmlDeviceGetHandleByUUID;
    pfn_nvmlDeviceGetHandleByIndex_v2  nvmlDeviceGetHandleByIndex_v2;
    pfn_nvmlDeviceGetMemoryInfo        nvmlDeviceGetMemoryInfo;
} CbStreamDriverExt;

static CbStreamDriverExt g_cb_ext;

static void ensure_cb_driver_ext_loaded_locked(void) {
    if (g_cb_ext.bound || !g_cuda.loaded || !g_cuda.dll) {
        return;
    }
    BIND_CU_FN(g_cb_ext.cuStreamCreate,  g_cuda.dll, "cuStreamCreate",      NULL);
    BIND_CU_FN(g_cb_ext.cuStreamDestroy, g_cuda.dll, "cuStreamDestroy_v2",  "cuStreamDestroy");
    BIND_CU_FN(g_cb_ext.cuMemGetInfo,    g_cuda.dll, "cuMemGetInfo_v2",     "cuMemGetInfo");
    BIND_CU_FN(g_cb_ext.cuDeviceGetUuid, g_cuda.dll, "cuDeviceGetUuid_v2",  "cuDeviceGetUuid");
    g_cb_ext.bound = 1;
}

static t4_dl_t open_nvml_library(void) {
#ifdef _WIN32
    return LoadLibraryA("nvml.dll");
#else
    void *h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        h = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
    }
    return h;
#endif
}

static int is_cuda_visible_devices_set(void) {
#ifdef _WIN32
    char buf[8];
    DWORD n = GetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", buf, (DWORD)sizeof(buf));
    return (n > 0u) ? 1 : 0;
#else
    const char *v = getenv("CUDA_VISIBLE_DEVICES");
    return (v && v[0] != '\0') ? 1 : 0;
#endif
}

static void format_gpu_uuid_ascii(const uint8_t b[16], char out[41]) {
    static const char hex[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    out[0] = 'G';
    out[1] = 'P';
    out[2] = 'U';
    out[3] = '-';
    size_t pos = 4u;
    for (size_t i = 0u; i < 16u; i++) {
        if (i == 4u || i == 6u || i == 8u || i == 10u) {
            out[pos++] = '-';
        }
        out[pos++] = hex[(b[i] >> 4) & 0x0Fu];
        out[pos++] = hex[b[i] & 0x0Fu];
    }
    out[pos] = '\0';
}

static int ensure_nvml_loaded_locked(void) {
    if (g_cb_ext.nvml_tried) {
        return g_cb_ext.nvml_ready ? T4_OK : T4_ERR_CUDA;
    }
    g_cb_ext.nvml_tried = 1;
    t4_dl_t h = open_nvml_library();
    if (!h) {
        return T4_ERR_CUDA;
    }
    g_cb_ext.nvml_dll = h;
    BIND_CU_FN(g_cb_ext.nvmlInit_v2,                   h, "nvmlInit_v2",                   "nvmlInit");
    BIND_CU_FN(g_cb_ext.nvmlDeviceGetHandleByUUID,     h, "nvmlDeviceGetHandleByUUID",     NULL);
    BIND_CU_FN(g_cb_ext.nvmlDeviceGetHandleByIndex_v2, h, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
    BIND_CU_FN(g_cb_ext.nvmlDeviceGetMemoryInfo,       h, "nvmlDeviceGetMemoryInfo",       NULL);

    if (!g_cb_ext.nvmlInit_v2 || !g_cb_ext.nvmlDeviceGetMemoryInfo ||
        (!g_cb_ext.nvmlDeviceGetHandleByUUID && !g_cb_ext.nvmlDeviceGetHandleByIndex_v2)) {
        return T4_ERR_CUDA;
    }
    if (g_cb_ext.nvmlInit_v2() != 0) {
        return T4_ERR_CUDA;
    }
    g_cb_ext.nvml_ready = 1;
    return T4_OK;
}

T4_API int32_t t4_gpu_mem_get_info(uint64_t *out_free_bytes, uint64_t *out_total_bytes) {
    if (!out_free_bytes || !out_total_bytes) {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_free_bytes = 0ULL;
    *out_total_bytes = 0ULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int drv_rc = ensure_cuda_driver_loaded_locked();
    if (drv_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return drv_rc;
    }
    ensure_cb_driver_ext_loaded_locked();
    if (!g_cb_ext.cuMemGetInfo) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }
    CUcontext cur = NULL;
    if (g_cuda.cuCtxGetCurrent(&cur) != 0 || cur == NULL) {
        if (g_cuda.module_ctx) {
            (void)g_cuda.cuCtxSetCurrent(g_cuda.module_ctx);
        } else if (g_cuda.primary_ctx) {
            (void)g_cuda.cuCtxSetCurrent(g_cuda.primary_ctx);
        }
    }
    size_t free_b = 0u;
    size_t total_b = 0u;
    CUresult cr = g_cb_ext.cuMemGetInfo(&free_b, &total_b);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    *out_free_bytes = (uint64_t)free_b;
    *out_total_bytes = (uint64_t)total_b;
    return T4_OK;
}

T4_API int32_t t4_gpu_nvml_free_bytes(
    uint32_t dev_idx,
    uint64_t *out_free_bytes,
    uint64_t *out_total_bytes
) {
    if (!out_free_bytes || !out_total_bytes) {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_free_bytes = 0ULL;
    *out_total_bytes = 0ULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    if (ensure_cuda_driver_loaded_locked() != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }
    ensure_cb_driver_ext_loaded_locked();
    if (ensure_nvml_loaded_locked() != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    void *nvml_handle = NULL;
    int nv_rc = -1;
    if (g_cuda.cuDeviceGet && g_cb_ext.cuDeviceGetUuid && g_cb_ext.nvmlDeviceGetHandleByUUID) {
        CUdevice cu_dev = 0;
        if (g_cuda.cuDeviceGet(&cu_dev, (int)dev_idx) == 0) {
            CUuuid uuid;
            memset(&uuid, 0, sizeof(uuid));
            if (g_cb_ext.cuDeviceGetUuid(&uuid, cu_dev) == 0) {
                char uuid_str[41];
                format_gpu_uuid_ascii(uuid.bytes, uuid_str);
                nv_rc = g_cb_ext.nvmlDeviceGetHandleByUUID(uuid_str, &nvml_handle);
            }
        }
    }
    if ((nv_rc != 0 || nvml_handle == NULL) &&
        g_cb_ext.nvmlDeviceGetHandleByIndex_v2 && !is_cuda_visible_devices_set()) {
        nv_rc = g_cb_ext.nvmlDeviceGetHandleByIndex_v2((unsigned int)dev_idx, &nvml_handle);
    }
    if (nv_rc != 0 || nvml_handle == NULL) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    NvmlMemoryInfoC mem;
    memset(&mem, 0, sizeof(mem));
    nv_rc = g_cb_ext.nvmlDeviceGetMemoryInfo(nvml_handle, &mem);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (nv_rc != 0) {
        return T4_ERR_CUDA;
    }
    *out_free_bytes = mem.free;
    *out_total_bytes = mem.total;
    return T4_OK;
}

T4_API int32_t t4_gpu_physical_vram_info(
    uint32_t dev_idx,
    uint64_t *out_free_bytes,
    uint64_t *out_total_bytes
) {
    if (!out_free_bytes || !out_total_bytes) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint64_t cu_free = 0ULL;
    uint64_t cu_total = 0ULL;
    int32_t cu_rc = t4_gpu_mem_get_info(&cu_free, &cu_total);

    uint64_t nv_free = 0ULL;
    uint64_t nv_total = 0ULL;
    int32_t nv_rc = t4_gpu_nvml_free_bytes(dev_idx, &nv_free, &nv_total);

    if (cu_rc == T4_OK && nv_rc == T4_OK) {
        *out_free_bytes = (nv_free < cu_free) ? nv_free : cu_free;
        *out_total_bytes = cu_total;
        return T4_OK;
    }
    if (cu_rc == T4_OK) {
        *out_free_bytes = cu_free;
        *out_total_bytes = cu_total;
        return T4_OK;
    }
    if (nv_rc == T4_OK) {
        *out_free_bytes = nv_free;
        *out_total_bytes = nv_total;
        return T4_OK;
    }
    *out_free_bytes = 0ULL;
    *out_total_bytes = 0ULL;
    return T4_ERR_CUDA;
}

/* ---------------- Unified 256B-Aligned Pinned Host Codebook Slab (`cb10`, `cb11`, `cb12`) ---------------- */

typedef struct CbGpuStreamPlan {
    uint64_t plan_uid;
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t num_steps;
    uint32_t scheme_bits;           /* 10, 11, or 12 */
    uint32_t codebook_capacity;     /* 512, 1024, or 4096 */
    uint32_t stripe_words_per_step; /* 80, 88, or 96 */
    uint32_t tail_nnz;
    uint32_t tail_cols_is_u16;      /* 1 -> u16 tail cols, 0 -> u32 tail cols */
    uint32_t has_bias;
    int      is_pinned;
    size_t   cb_offset;
    size_t   stripes_offset;
    size_t   tail_row_ptr_offset;
    size_t   tail_col_offset;
    size_t   tail_val_offset;
    size_t   bias_offset;
    size_t   total_bytes;
    uint8_t *host_block;
} CbGpuStreamPlan;

typedef struct CbStagedDevicePtrs {
    uint64_t d_codebook_u16;
    uint64_t d_packed_u32;
    uint64_t d_tail_row_ptr;
    uint64_t d_tail_col;
    uint64_t d_tail_val_u16;
    uint64_t d_bias_u16;
    uint32_t m_rows;
    uint32_t k_cols;
    uint32_t num_steps;
    uint32_t scheme_bits;
    uint32_t codebook_capacity;
    uint32_t stripe_words_per_step;
    uint32_t tail_nnz;
    uint32_t tail_cols_is_u16;
    uint32_t has_bias;
    uint32_t slot_used;
} CbStagedDevicePtrs;

_Static_assert(sizeof(CbStagedDevicePtrs) == 88u, "CbStagedDevicePtrs ABI size must be 88 bytes");

/* ---------------- Per-Context 2-Slot Ping-Pong Device Staging Ring ---------------- */

#define CB_CU_STREAM_NON_BLOCKING 0x1u
#define CB_CU_EVENT_DISABLE_TIMING 0x2u

typedef struct CbAsyncStagingRing {
    CUcontext   ring_ctx;
    CUstream    copy_stream;
    CUdeviceptr stage_buf[2];
    size_t      stage_cap[2];
    CUevent     copy_done_ev[2];
    CUevent     compute_done_ev[2];
    uint64_t    staged_uid[2];
    int         copy_recorded[2];
    int         compute_recorded[2];
    int         handles_created;

    uint64_t    next_plan_uid;
    uint64_t    active_stream_plans_count;
    uint64_t    pinned_host_bytes;
    uint64_t    h2d_enqueue_count;
    uint64_t    h2d_bytes_transferred;
    uint64_t    tag_hit_skip_count;
} CbAsyncStagingRing;

static CbAsyncStagingRing g_cb_ring;

static uint64_t cb_alloc_monotonic_uid_locked(void) {
    g_cb_ring.next_plan_uid += 1ULL;
    if (g_cb_ring.next_plan_uid == 0ULL) {
        g_cb_ring.next_plan_uid = 1ULL;
    }
    return g_cb_ring.next_plan_uid;
}

static void cb_sync_ring_streams_locked(void) {
    if (g_cb_ring.copy_stream && g_cuda.cuStreamSynchronize) {
        (void)g_cuda.cuStreamSynchronize(g_cb_ring.copy_stream);
    }
    sync_last_stream_or_ctx_locked();
    if (g_cuda.cuCtxSynchronize) {
        (void)g_cuda.cuCtxSynchronize();
    }
}

static void t4_gpu_cb_stream_release_ring_locked(void) {
    if (!g_cuda.loaded) {
        g_cb_ring.ring_ctx = NULL;
        g_cb_ring.copy_stream = NULL;
        for (uint32_t s = 0u; s < 2u; s++) {
            g_cb_ring.stage_buf[s] = 0ULL;
            g_cb_ring.stage_cap[s] = 0u;
            g_cb_ring.copy_done_ev[s] = NULL;
            g_cb_ring.compute_done_ev[s] = NULL;
            g_cb_ring.staged_uid[s] = 0ULL;
            g_cb_ring.copy_recorded[s] = 0;
            g_cb_ring.compute_recorded[s] = 0;
        }
        g_cb_ring.handles_created = 0;
        return;
    }

    int has_any = g_cb_ring.handles_created
        || (g_cb_ring.stage_buf[0] != 0ULL)
        || (g_cb_ring.stage_buf[1] != 0ULL);
    if (!has_any) {
        return;
    }

    ensure_cb_driver_ext_loaded_locked();

    CUcontext prev_ctx = NULL;
    int switched_ctx = 0;
    if (g_cb_ring.ring_ctx && g_cuda.cuCtxGetCurrent && g_cuda.cuCtxSetCurrent) {
        if (g_cuda.cuCtxGetCurrent(&prev_ctx) == 0 && prev_ctx != g_cb_ring.ring_ctx) {
            if (g_cuda.cuCtxSetCurrent(g_cb_ring.ring_ctx) == 0) {
                switched_ctx = 1;
            }
        }
    }

    cb_sync_ring_streams_locked();

    for (uint32_t s = 0u; s < 2u; s++) {
        if (g_cb_ring.copy_done_ev[s] && g_cuda.cuEventDestroy) {
            (void)g_cuda.cuEventDestroy(g_cb_ring.copy_done_ev[s]);
        }
        if (g_cb_ring.compute_done_ev[s] && g_cuda.cuEventDestroy) {
            (void)g_cuda.cuEventDestroy(g_cb_ring.compute_done_ev[s]);
        }
        if (g_cb_ring.stage_buf[s] != 0ULL && g_cuda.cuMemFree) {
            (void)g_cuda.cuMemFree(g_cb_ring.stage_buf[s]);
        }
        g_cb_ring.copy_done_ev[s] = NULL;
        g_cb_ring.compute_done_ev[s] = NULL;
        g_cb_ring.stage_buf[s] = 0ULL;
        g_cb_ring.stage_cap[s] = 0u;
        g_cb_ring.staged_uid[s] = 0ULL;
        g_cb_ring.copy_recorded[s] = 0;
        g_cb_ring.compute_recorded[s] = 0;
    }

    if (g_cb_ring.copy_stream && g_cb_ext.cuStreamDestroy) {
        (void)g_cb_ext.cuStreamDestroy(g_cb_ring.copy_stream);
    }
    g_cb_ring.copy_stream = NULL;
    g_cb_ring.ring_ctx = NULL;
    g_cb_ring.handles_created = 0;

    if (switched_ctx && prev_ctx) {
        (void)g_cuda.cuCtxSetCurrent(prev_ctx);
    }
}

static int32_t cb_ring_ensure_handles_locked(void) {
    ensure_cb_driver_ext_loaded_locked();

    CUcontext cur = NULL;
    if (g_cuda.cuCtxGetCurrent(&cur) != 0 || cur == NULL) {
        cur = g_cuda.module_ctx;
    }
    if (g_cb_ring.handles_created && g_cb_ring.ring_ctx != NULL && cur != NULL && cur != g_cb_ring.ring_ctx) {
        t4_gpu_cb_stream_release_ring_locked();
    }
    if (g_cb_ring.handles_created) {
        return T4_OK;
    }

    if (!g_cuda.cuEventCreate || !g_cuda.cuEventRecord || !g_cuda.cuStreamWaitEvent) {
        return T4_ERR_CUDA;
    }

    if (g_cb_ext.cuStreamCreate) {
        CUresult crs = g_cb_ext.cuStreamCreate(&g_cb_ring.copy_stream, CB_CU_STREAM_NON_BLOCKING);
        if (crs != 0) {
            g_cuda.last_err = crs;
            g_cb_ring.copy_stream = NULL;
            return T4_ERR_CUDA;
        }
    } else {
        g_cb_ring.copy_stream = NULL;
    }

    for (uint32_t s = 0u; s < 2u; s++) {
        CUresult cr1 = g_cuda.cuEventCreate(&g_cb_ring.copy_done_ev[s], CB_CU_EVENT_DISABLE_TIMING);
        if (cr1 != 0) {
            g_cuda.last_err = cr1;
            t4_gpu_cb_stream_release_ring_locked();
            return T4_ERR_CUDA;
        }
        CUresult cr2 = g_cuda.cuEventCreate(&g_cb_ring.compute_done_ev[s], CB_CU_EVENT_DISABLE_TIMING);
        if (cr2 != 0) {
            g_cuda.last_err = cr2;
            t4_gpu_cb_stream_release_ring_locked();
            return T4_ERR_CUDA;
        }
        g_cb_ring.staged_uid[s] = 0ULL;
        g_cb_ring.copy_recorded[s] = 0;
        g_cb_ring.compute_recorded[s] = 0;
    }

    g_cb_ring.ring_ctx = cur;
    g_cb_ring.handles_created = 1;
    return T4_OK;
}

static int32_t cb_ring_reserve_both_slots_locked(size_t max_slab_bytes) {
    if (max_slab_bytes == 0u) {
        return T4_OK;
    }
    int32_t hrc = cb_ring_ensure_handles_locked();
    if (hrc != T4_OK) {
        return hrc;
    }
    size_t req = align_up_256(max_slab_bytes);
    if (req < max_slab_bytes) {
        return T4_ERR_ALLOCATION_FAILED;
    }
    if (g_cb_ring.stage_cap[0] >= req && g_cb_ring.stage_cap[1] >= req) {
        return T4_OK;
    }

    cb_sync_ring_streams_locked();

    for (uint32_t s = 0u; s < 2u; s++) {
        if (g_cb_ring.stage_cap[s] < req) {
            if (g_cb_ring.stage_buf[s] != 0ULL) {
                g_cuda.cuMemFree(g_cb_ring.stage_buf[s]);
                g_cb_ring.stage_buf[s] = 0ULL;
                g_cb_ring.stage_cap[s] = 0u;
            }
            g_cb_ring.staged_uid[s] = 0ULL;
            g_cb_ring.copy_recorded[s] = 0;
            g_cb_ring.compute_recorded[s] = 0;

            CUresult cr = g_cuda.cuMemAlloc(&g_cb_ring.stage_buf[s], req);
            if (cr != 0) {
                g_cuda.last_err = cr;
                /* Roll back partial allocation so ring never sits half-sized */
                for (uint32_t k = 0u; k < 2u; k++) {
                    if (g_cb_ring.stage_buf[k] != 0ULL) {
                        g_cuda.cuMemFree(g_cb_ring.stage_buf[k]);
                        g_cb_ring.stage_buf[k] = 0ULL;
                        g_cb_ring.stage_cap[k] = 0u;
                    }
                    g_cb_ring.staged_uid[k] = 0ULL;
                    g_cb_ring.copy_recorded[k] = 0;
                    g_cb_ring.compute_recorded[k] = 0;
                }
                return T4_ERR_CUDA;
            }
            g_cb_ring.stage_cap[s] = req;
        }
    }
    return T4_OK;
}

static int32_t cb_ring_prefetch_raw_locked(
    const uint8_t *host_block,
    size_t total_bytes,
    uint64_t plan_uid,
    uint32_t slot
) {
    if (!host_block || total_bytes == 0u || plan_uid == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t s = slot & 1u;
    int32_t rrc = cb_ring_reserve_both_slots_locked(total_bytes);
    if (rrc != T4_OK) {
        return rrc;
    }

    /* Tag Short-Circuit: 0 PCIe traffic when `plan_uid` is already staged in `stage_buf[s]`! */
    if (g_cb_ring.staged_uid[s] == plan_uid) {
        g_cb_ring.tag_hit_skip_count += 1ULL;
        return T4_OK;
    }

    /* GPU-only stream ordering wait: copy_stream waits for prior compute consumer of stage_buf[s] */
    if (g_cb_ring.compute_recorded[s]) {
        CUresult crw = g_cuda.cuStreamWaitEvent(
            g_cb_ring.copy_stream, g_cb_ring.compute_done_ev[s], 0u
        );
        if (crw != 0) {
            g_cuda.last_err = crw;
            return T4_ERR_CUDA;
        }
    }

    /* Single-burst async HtoD DMA transfer on dedicated non-blocking copy_stream */
    CUresult crcp;
    if (g_cuda.cuMemcpyHtoDAsync) {
        crcp = g_cuda.cuMemcpyHtoDAsync(
            g_cb_ring.stage_buf[s], host_block, total_bytes, g_cb_ring.copy_stream
        );
    } else {
        crcp = g_cuda.cuMemcpyHtoD(g_cb_ring.stage_buf[s], host_block, total_bytes);
    }
    if (crcp != 0) {
        g_cuda.last_err = crcp;
        g_cb_ring.staged_uid[s] = 0ULL;
        return T4_ERR_CUDA;
    }

    CUresult crev = g_cuda.cuEventRecord(g_cb_ring.copy_done_ev[s], g_cb_ring.copy_stream);
    if (crev != 0) {
        g_cuda.last_err = crev;
        g_cb_ring.staged_uid[s] = 0ULL;
        return T4_ERR_CUDA;
    }

    g_cb_ring.copy_recorded[s] = 1;
    g_cb_ring.staged_uid[s] = plan_uid;
    g_cb_ring.h2d_enqueue_count += 1ULL;
    g_cb_ring.h2d_bytes_transferred += (uint64_t)total_bytes;
    return T4_OK;
}

static int32_t cb_ring_wait_slot_on_compute_locked(
    const uint8_t *host_block,
    size_t total_bytes,
    uint64_t plan_uid,
    uint32_t slot,
    CUstream compute_stream,
    CUdeviceptr *out_stage_base
) {
    uint32_t s = slot & 1u;
    if (!g_cb_ring.handles_created || g_cb_ring.staged_uid[s] != plan_uid) {
        int32_t prc = cb_ring_prefetch_raw_locked(host_block, total_bytes, plan_uid, s);
        if (prc != T4_OK) {
            return prc;
        }
    }
    if (g_cb_ring.copy_recorded[s]) {
        CUresult crw = g_cuda.cuStreamWaitEvent(compute_stream, g_cb_ring.copy_done_ev[s], 0u);
        if (crw != 0) {
            g_cuda.last_err = crw;
            return T4_ERR_CUDA;
        }
    }
    *out_stage_base = g_cb_ring.stage_buf[s];
    return T4_OK;
}

static int32_t cb_ring_mark_compute_done_locked(uint32_t slot, CUstream compute_stream) {
    uint32_t s = slot & 1u;
    if (!g_cb_ring.handles_created || !g_cb_ring.compute_done_ev[s]) {
        return T4_ERR_BAD_ARGUMENT;
    }
    CUresult cr = g_cuda.cuEventRecord(g_cb_ring.compute_done_ev[s], compute_stream);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    g_cb_ring.compute_recorded[s] = 1;
    return T4_OK;
}

/* ---------------- Public C-ABI Exports for Codebook & T4 Async Auto-Streaming ---------------- */

T4_API int32_t t4_gpu_cb_stream_plan_create_raw(
    const char *ptx_path,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t num_steps,
    uint32_t scheme_bits,
    uint32_t codebook_capacity,
    uint32_t stripe_words_per_step,
    uint32_t tail_nnz,
    uint32_t tail_cols_is_u16,
    uint32_t has_bias,
    uint64_t packed_stripes_len_u32,
    const uint16_t *codebook_u16_ptr,
    const uint32_t *packed_stripes_u32_ptr,
    const uint32_t *tail_row_ptr,
    const void *tail_col_ptr,
    const uint16_t *tail_val_u16_ptr,
    const uint16_t *bias_u16_ptr,
    CbGpuStreamPlan **out_stream_plan
) {
    if (!out_stream_plan) {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_stream_plan = NULL;
    if (m_rows == 0u || k_cols == 0u || codebook_capacity == 0u || !codebook_u16_ptr || !tail_row_ptr) {
        return T4_ERR_BAD_ARGUMENT;
    }
    if (tail_nnz > 0u && (!tail_col_ptr || !tail_val_u16_ptr)) {
        return T4_ERR_BAD_ARGUMENT;
    }
    if (has_bias != 0u && !bias_u16_ptr) {
        return T4_ERR_BAD_ARGUMENT;
    }
    if (packed_stripes_len_u32 > (uint64_t)(SIZE_MAX / sizeof(uint32_t))) {
        return T4_ERR_ALLOCATION_FAILED;
    }

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (st != T4_OK) {
        return st;
    }

    size_t cb_bytes = (size_t)codebook_capacity * sizeof(uint16_t);
    size_t stripes_actual = (size_t)packed_stripes_len_u32 * sizeof(uint32_t);
    size_t stripes_alloc = (stripes_actual > 0u) ? stripes_actual : sizeof(uint32_t);
    size_t trp_bytes = ((size_t)m_rows + 1u) * sizeof(uint32_t);
    size_t tcol_elem = (tail_cols_is_u16 != 0u) ? sizeof(uint16_t) : sizeof(uint32_t);
    size_t tcol_actual = (size_t)tail_nnz * tcol_elem;
    size_t tcol_alloc = (tcol_actual > 0u) ? tcol_actual : tcol_elem;
    size_t tval_actual = (size_t)tail_nnz * sizeof(uint16_t);
    size_t tval_alloc = (tval_actual > 0u) ? tval_actual : sizeof(uint16_t);
    size_t bias_actual = (has_bias != 0u) ? ((size_t)m_rows * sizeof(uint16_t)) : 0u;

    size_t cb_off      = 0u;
    size_t stripes_off = align_up_256(cb_off + cb_bytes);
    size_t trp_off     = align_up_256(stripes_off + stripes_alloc);
    size_t tcol_off    = align_up_256(trp_off + trp_bytes);
    size_t tval_off    = align_up_256(tcol_off + tcol_alloc);
    size_t bias_off    = align_up_256(tval_off + tval_alloc);
    size_t total_bytes = align_up_256(bias_off + bias_actual);

    if (total_bytes < stripes_actual || total_bytes < bias_off) {
        return T4_ERR_ALLOCATION_FAILED;
    }

    CbGpuStreamPlan *sp = (CbGpuStreamPlan *)calloc(1u, sizeof(CbGpuStreamPlan));
    if (!sp) {
        return T4_ERR_ALLOCATION_FAILED;
    }

    uint8_t *blk = t4_page_alloc(total_bytes);
    if (!blk) {
        free(sp);
        return T4_ERR_ALLOCATION_FAILED;
    }

    memcpy(blk + cb_off, codebook_u16_ptr, cb_bytes);
    if (stripes_actual > 0u && packed_stripes_u32_ptr) {
        memcpy(blk + stripes_off, packed_stripes_u32_ptr, stripes_actual);
    }
    memcpy(blk + trp_off, tail_row_ptr, trp_bytes);
    if (tcol_actual > 0u && tail_col_ptr) {
        memcpy(blk + tcol_off, tail_col_ptr, tcol_actual);
    }
    if (tval_actual > 0u && tail_val_u16_ptr) {
        memcpy(blk + tval_off, tail_val_u16_ptr, tval_actual);
    }
    if (bias_actual > 0u && bias_u16_ptr) {
        memcpy(blk + bias_off, bias_u16_ptr, bias_actual);
    }

    sp->m_rows                = m_rows;
    sp->k_cols                = k_cols;
    sp->num_steps             = num_steps;
    sp->scheme_bits           = scheme_bits;
    sp->codebook_capacity     = codebook_capacity;
    sp->stripe_words_per_step = stripe_words_per_step;
    sp->tail_nnz              = tail_nnz;
    sp->tail_cols_is_u16      = (tail_cols_is_u16 != 0u) ? 1u : 0u;
    sp->has_bias              = (has_bias != 0u) ? 1u : 0u;
    sp->cb_offset             = cb_off;
    sp->stripes_offset        = stripes_off;
    sp->tail_row_ptr_offset   = trp_off;
    sp->tail_col_offset       = tcol_off;
    sp->tail_val_offset       = tval_off;
    sp->bias_offset           = bias_off;
    sp->total_bytes           = total_bytes;
    sp->host_block            = blk;

    t4_mutex_lock(&g_cuda.ws_cs);
    if (g_cuda.cuMemHostRegister) {
        if (g_cuda.cuMemHostRegister(blk, total_bytes, 0u) == 0) {
            sp->is_pinned = 1;
        }
    }
    sp->plan_uid = cb_alloc_monotonic_uid_locked();
    g_cb_ring.active_stream_plans_count += 1ULL;
    g_cb_ring.pinned_host_bytes += (uint64_t)total_bytes;
    t4_mutex_unlock(&g_cuda.ws_cs);

    *out_stream_plan = sp;
    return T4_OK;
}

T4_API int32_t t4_gpu_cb_stream_plan_create_cb10(
    const Cb10Plan *cpu_plan,
    const char *ptx_path,
    CbGpuStreamPlan **out_stream_plan
) {
    if (!cpu_plan || !out_stream_plan) {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_stream_plan = NULL;
    Cb10DeviceView vw;
    memset(&vw, 0, sizeof(vw));
    if (rust_cb10_plan_get_device_view(cpu_plan, &vw) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }
    const void *tcol_ptr = (vw.tail_cols_is_u16 != 0u)
        ? (const void *)vw.tail_col_u16_ptr
        : (const void *)vw.tail_col_u32_ptr;
    return t4_gpu_cb_stream_plan_create_raw(
        ptx_path,
        vw.m_rows,
        vw.k_cols,
        vw.num_steps,
        vw.scheme_bits,
        vw.codebook_capacity,
        vw.stripe_words_per_step,
        vw.tail_nnz,
        vw.tail_cols_is_u16,
        vw.has_bias,
        vw.packed_stripes_len_u32,
        vw.mag_codebook_u16_ptr,
        vw.packed_stripes_u32_ptr,
        vw.tail_row_ptr,
        tcol_ptr,
        vw.tail_val_u16_ptr,
        vw.bias_u16_ptr,
        out_stream_plan
    );
}

T4_API int32_t t4_gpu_cb_stream_plan_create_cb12(
    const Cb12Plan *cpu_plan,
    const char *ptx_path,
    CbGpuStreamPlan **out_stream_plan
) {
    if (!cpu_plan || !out_stream_plan) {
        return T4_ERR_BAD_ARGUMENT;
    }
    *out_stream_plan = NULL;
    Cb12DeviceView vw;
    memset(&vw, 0, sizeof(vw));
    if (rust_cb12_plan_get_device_view(cpu_plan, &vw) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }
    return t4_gpu_cb_stream_plan_create_raw(
        ptx_path,
        vw.m_rows,
        vw.k_cols,
        vw.num_steps,
        12u,
        4096u,
        96u,
        vw.tail_nnz,
        0u,
        vw.has_bias,
        vw.packed_stripes_len_u32,
        vw.codebook_u16_ptr,
        vw.packed_stripes_u32_ptr,
        vw.tail_row_ptr,
        (const void *)vw.tail_col_u32_ptr,
        vw.tail_val_u16_ptr,
        vw.bias_u16_ptr,
        out_stream_plan
    );
}

T4_API void t4_gpu_cb_stream_plan_destroy(CbGpuStreamPlan *sp) {
    if (!sp) {
        return;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int need_sync = 0;
    for (uint32_t s = 0u; s < 2u; s++) {
        if (sp->plan_uid != 0ULL && g_cb_ring.staged_uid[s] == sp->plan_uid) {
            g_cb_ring.staged_uid[s] = 0ULL;
            need_sync = 1;
        }
    }
    if (g_cb_ring.active_stream_plans_count > 0ULL) {
        g_cb_ring.active_stream_plans_count -= 1ULL;
    }
    if (g_cb_ring.pinned_host_bytes >= (uint64_t)sp->total_bytes) {
        g_cb_ring.pinned_host_bytes -= (uint64_t)sp->total_bytes;
    } else {
        g_cb_ring.pinned_host_bytes = 0ULL;
    }
    if (sp->host_block && g_cuda.loaded) {
        if (need_sync || sp->is_pinned) {
            cb_sync_ring_streams_locked();
        }
        if (sp->is_pinned && g_cuda.cuMemHostUnregister) {
            (void)g_cuda.cuMemHostUnregister(sp->host_block);
        }
    }
    t4_mutex_unlock(&g_cuda.ws_cs);

    if (sp->host_block) {
        t4_page_free(sp->host_block);
    }
    free(sp);
}

T4_API uint64_t t4_gpu_cb_stream_plan_bytes(const CbGpuStreamPlan *sp) {
    return sp ? (uint64_t)sp->total_bytes : 0ULL;
}

T4_API uint64_t t4_gpu_cb_stream_plan_uid(const CbGpuStreamPlan *sp) {
    return sp ? sp->plan_uid : 0ULL;
}

T4_API int32_t t4_gpu_cb_stream_plan_is_pinned(const CbGpuStreamPlan *sp) {
    return sp ? (int32_t)sp->is_pinned : 0;
}

T4_API int32_t t4_gpu_cb_stream_reserve_ring(size_t max_slab_bytes) {
    if (max_slab_bytes == 0u) {
        return T4_OK;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = cb_ring_reserve_both_slots_locked(max_slab_bytes);
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb_stream_prefetch_async(
    const CbGpuStreamPlan *sp,
    uint32_t slot,
    uint64_t compute_stream_handle
) {
    (void)compute_stream_handle;
    if (!sp || !sp->host_block || sp->total_bytes == 0u) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = cb_ring_prefetch_raw_locked(
        sp->host_block, sp->total_bytes, sp->plan_uid, slot & 1u
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb_stream_bind_slot_for_compute(
    const CbGpuStreamPlan *sp,
    uint32_t slot,
    uint64_t compute_stream_handle,
    CbStagedDevicePtrs *out_ptrs
) {
    if (!sp || !sp->host_block || !out_ptrs) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t s = slot & 1u;
    CUstream compute_stream = (CUstream)(uintptr_t)compute_stream_handle;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }

    CUdeviceptr d_base = 0ULL;
    int32_t wrc = cb_ring_wait_slot_on_compute_locked(
        sp->host_block, sp->total_bytes, sp->plan_uid, s, compute_stream, &d_base
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (wrc != T4_OK) {
        return wrc;
    }

    uint64_t base64 = (uint64_t)d_base;
    out_ptrs->d_codebook_u16        = base64 + (uint64_t)sp->cb_offset;
    out_ptrs->d_packed_u32          = base64 + (uint64_t)sp->stripes_offset;
    out_ptrs->d_tail_row_ptr        = base64 + (uint64_t)sp->tail_row_ptr_offset;
    out_ptrs->d_tail_col            = base64 + (uint64_t)sp->tail_col_offset;
    out_ptrs->d_tail_val_u16        = base64 + (uint64_t)sp->tail_val_offset;
    out_ptrs->d_bias_u16            = sp->has_bias ? (base64 + (uint64_t)sp->bias_offset) : 0ULL;
    out_ptrs->m_rows                = sp->m_rows;
    out_ptrs->k_cols                = sp->k_cols;
    out_ptrs->num_steps             = sp->num_steps;
    out_ptrs->scheme_bits           = sp->scheme_bits;
    out_ptrs->codebook_capacity     = sp->codebook_capacity;
    out_ptrs->stripe_words_per_step = sp->stripe_words_per_step;
    out_ptrs->tail_nnz              = sp->tail_nnz;
    out_ptrs->tail_cols_is_u16      = sp->tail_cols_is_u16;
    out_ptrs->has_bias              = sp->has_bias;
    out_ptrs->slot_used             = s;
    return T4_OK;
}

T4_API int32_t t4_gpu_cb_stream_mark_compute_done(
    uint32_t slot,
    uint64_t compute_stream_handle
) {
    CUstream compute_stream = (CUstream)(uintptr_t)compute_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t rc = cb_ring_mark_compute_done_locked(slot & 1u, compute_stream);
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

/* Ready-to-run streamed `cb12` GEMV (`B = 1..4`) and unpack launchers directly on `stage_buf[slot]` */

T4_API int32_t t4_gpu_cb12_stream_gemv_dev(
    const CbGpuStreamPlan *sp,
    uint32_t slot,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t compute_stream_handle
) {
    if (!sp || sp->scheme_bits != 12u || num_drives == 0u || num_drives > 4u ||
        d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t s = slot & 1u;
    CUstream compute_stream = (CUstream)(uintptr_t)compute_stream_handle;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }

    CUdeviceptr d_base = 0ULL;
    int32_t wrc = cb_ring_wait_slot_on_compute_locked(
        sp->host_block, sp->total_bytes, sp->plan_uid, s, compute_stream, &d_base
    );
    if (wrc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return wrc;
    }

    uint32_t rows_per_cta = (num_drives == 1u) ? ((sp->m_rows >= 3072u) ? 32u : 16u) : 8u;
    uint32_t grid_x = (sp->m_rows + rows_per_cta - 1u) / rows_per_cta;
    if (grid_x == 0u) grid_x = 1u;

    CUdeviceptr d_cb   = d_base + (CUdeviceptr)sp->cb_offset;
    CUdeviceptr d_st   = d_base + (CUdeviceptr)sp->stripes_offset;
    CUdeviceptr d_trp  = d_base + (CUdeviceptr)sp->tail_row_ptr_offset;
    CUdeviceptr d_tcol = d_base + (CUdeviceptr)sp->tail_col_offset;
    CUdeviceptr d_tval = d_base + (CUdeviceptr)sp->tail_val_offset;
    CUdeviceptr d_bias = sp->has_bias ? (d_base + (CUdeviceptr)sp->bias_offset) : 0ULL;
    CUdeviceptr d_x    = (CUdeviceptr)d_x_bf16;
    CUdeviceptr d_out  = (CUdeviceptr)d_out_bf16;
    uint32_t m_rows    = sp->m_rows;
    uint32_t k_cols    = sp->k_cols;
    uint32_t num_steps = sp->num_steps;
    uint32_t has_bias  = sp->has_bias;

    void *kargs[13] = {
        &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
        &d_x, &d_out,
        &m_rows, &k_cols, &num_steps, &num_drives, &has_bias
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_cb12_gemv,
        grid_x, 1u, 1u,
        256u, 1u, 1u,
        0u, compute_stream, kargs, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    int32_t mrc = cb_ring_mark_compute_done_locked(s, compute_stream);
    t4_mutex_unlock(&g_cuda.ws_cs);
    return mrc;
}

T4_API int32_t t4_gpu_cb12_stream_unpack_dev(
    const CbGpuStreamPlan *sp,
    uint32_t slot,
    uint64_t d_out_w_bf16,
    uint64_t compute_stream_handle
) {
    if (!sp || sp->scheme_bits != 12u || d_out_w_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t s = slot & 1u;
    CUstream compute_stream = (CUstream)(uintptr_t)compute_stream_handle;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }

    CUdeviceptr d_base = 0ULL;
    int32_t wrc = cb_ring_wait_slot_on_compute_locked(
        sp->host_block, sp->total_bytes, sp->plan_uid, s, compute_stream, &d_base
    );
    if (wrc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return wrc;
    }

    uint32_t grid_x = (sp->m_rows + 7u) / 8u;
    if (grid_x == 0u) grid_x = 1u;

    CUdeviceptr d_cb   = d_base + (CUdeviceptr)sp->cb_offset;
    CUdeviceptr d_st   = d_base + (CUdeviceptr)sp->stripes_offset;
    CUdeviceptr d_trp  = d_base + (CUdeviceptr)sp->tail_row_ptr_offset;
    CUdeviceptr d_tcol = d_base + (CUdeviceptr)sp->tail_col_offset;
    CUdeviceptr d_tval = d_base + (CUdeviceptr)sp->tail_val_offset;
    CUdeviceptr d_out  = (CUdeviceptr)d_out_w_bf16;
    uint32_t m_rows    = sp->m_rows;
    uint32_t k_cols    = sp->k_cols;
    uint32_t num_steps = sp->num_steps;

    void *kargs[9] = {
        &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_out,
        &m_rows, &k_cols, &num_steps
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_cb12_unpack,
        grid_x, 1u, 1u,
        256u, 1u, 1u,
        0u, compute_stream, kargs, NULL
    );
    if (cr != 0) {
        g_cuda.last_err = cr;
        t4_mutex_unlock(&g_cuda.ws_cs);
        return T4_ERR_CUDA;
    }

    int32_t mrc = cb_ring_mark_compute_done_locked(s, compute_stream);
    t4_mutex_unlock(&g_cuda.ws_cs);
    return mrc;
}

/* Shared 2-slot double-buffered async ring entrypoints for `T4GpuStreamPlan` (`patch_exact_zero_mul_bf16`) */

T4_API uint64_t t4_gpu_stream_alloc_uid(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t uid = cb_alloc_monotonic_uid_locked();
    t4_mutex_unlock(&g_cuda.ws_cs);
    return uid;
}

T4_API int32_t t4_gpu_t4_stream_prefetch_async(
    const T4GpuStreamPlan *sp,
    uint64_t plan_uid,
    uint32_t slot,
    uint64_t compute_stream_handle
) {
    (void)compute_stream_handle;
    if (!sp || !sp->host_block || sp->total_bytes == 0u || plan_uid == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = cb_ring_prefetch_raw_locked(
        sp->host_block, sp->total_bytes, plan_uid, slot & 1u
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_t4_execute_stream_slot_dev(
    const T4GpuStreamPlan *sp,
    uint64_t plan_uid,
    uint32_t slot,
    uint32_t num_drives,
    uint64_t d_drives_bf16,
    const uint64_t *d_bank_outputs,
    const uint64_t *d_bank_biases,
    uint64_t compute_stream_handle
) {
    if (!sp || !sp->host_block || plan_uid == 0ULL || num_drives == 0u ||
        d_drives_bf16 == 0ULL || !d_bank_outputs) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t s = slot & 1u;
    CUstream compute_stream = (CUstream)(uintptr_t)compute_stream_handle;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }

    order_workspace_across_streams_locked(compute_stream);

    CUdeviceptr d_base = 0ULL;
    int32_t wrc = cb_ring_wait_slot_on_compute_locked(
        sp->host_block, sp->total_bytes, plan_uid, s, compute_stream, &d_base
    );
    if (wrc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return wrc;
    }

    T4GpuPlan temp_gp;
    memset(&temp_gp, 0, sizeof(temp_gp));
    temp_gp.num_banks              = sp->num_banks;
    temp_gp.total_rows             = sp->total_rows;
    temp_gp.columns                = sp->columns;
    temp_gp.eff_columns            = sp->eff_columns;
    temp_gp.has_affine_bias        = sp->has_affine_bias;
    temp_gp.num_blocks4            = sp->num_blocks4;
    temp_gp.slots_is_u16           = sp->slots_is_u16;
    temp_gp.has_nonempty_row       = sp->has_nonempty_row;
    temp_gp.max_nonempty_row_extra = sp->max_nonempty_row_extra;
    temp_gp.vram_bytes             = (uint64_t)sp->total_bytes;
    temp_gp.banks                  = sp->banks;
    temp_gp.d_rows                 = d_base;
    temp_gp.d_planes               = d_base + (CUdeviceptr)sp->planes_offset;
    if (sp->slots_is_u16) {
        temp_gp.d_slots_u16 = d_base + (CUdeviceptr)sp->slots_offset;
    } else {
        temp_gp.d_slots_u32 = d_base + (CUdeviceptr)sp->slots_offset;
    }

    int32_t lrc = launch_t4_ptx_on_plan_locked(
        &temp_gp, num_drives, d_drives_bf16, d_bank_outputs, d_bank_biases, compute_stream
    );
    if (lrc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return lrc;
    }

    int32_t mrc = cb_ring_mark_compute_done_locked(s, compute_stream);
    t4_mutex_unlock(&g_cuda.ws_cs);
    return mrc;
}

/* ---------------- Metrics & Lifecycle Telemetry C-ABI Exports ---------------- */

T4_API uint64_t t4_gpu_cb_stream_ring_vram_bytes(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t total = 0ULL;
    for (uint32_t s = 0u; s < 2u; s++) {
        if (g_cb_ring.stage_buf[s] != 0ULL) {
            total += (uint64_t)g_cb_ring.stage_cap[s];
        }
    }
    t4_mutex_unlock(&g_cuda.ws_cs);
    return total;
}

T4_API uint64_t t4_gpu_cb_stream_pinned_host_bytes(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t b = g_cb_ring.pinned_host_bytes;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return b;
}

T4_API uint64_t t4_gpu_cb_stream_groups_count(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t n = g_cb_ring.active_stream_plans_count;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return n;
}

T4_API uint64_t t4_gpu_cb_stream_h2d_Enqueue_count(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t c = g_cb_ring.h2d_enqueue_count;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return c;
}

T4_API uint64_t t4_gpu_cb_stream_h2d_enqueue_count(void) {
    return t4_gpu_cb_stream_h2d_Enqueue_count();
}

T4_API uint64_t t4_gpu_cb_stream_h2d_bytes_transferred(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t b = g_cb_ring.h2d_bytes_transferred;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return b;
}

T4_API uint64_t t4_gpu_cb_stream_tag_hit_count(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    uint64_t hits = g_cb_ring.tag_hit_skip_count;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return hits;
}

T4_API void t4_gpu_cb_stream_reset_counters(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    g_cb_ring.h2d_enqueue_count = 0ULL;
    g_cb_ring.h2d_bytes_transferred = 0ULL;
    g_cb_ring.tag_hit_skip_count = 0ULL;
    t4_mutex_unlock(&g_cuda.ws_cs);
}

T4_API void t4_gpu_cb_stream_release_ring(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    t4_gpu_cb_stream_release_ring_locked();
    t4_mutex_unlock(&g_cuda.ws_cs);
}

/* =========================================================================
 * 7-Lever GPU Extensions:
 *   - Hardware SM 8.0+ `mma.sync` & SM 7.0 Zero-Scratch Tiled GEMM (`B >= 5`)
 *   - Sign-Split `cb10`/`cb11` (`1.28 B/wt`, `0`-ULP) Resident & Staged Plans
 *   - Fused `[Gate; Up] -> SiLU(Gate) * Up` SwiGLU MLP Launchers (`B >= 1`)
 *   - Shared Compressed `Embedding + LMHead` Row-Gather Launchers
 *   - Single-CTA `.shared`-SRAM Fused 2D-FFT `BCCB` Launchers (`BF16` & `FP32`)
 *   - Exact `i576` Dyadic Accumulator & `K64 CSD-Horner-T5` GPU PTX Launchers
 * ========================================================================= */

T4_API int32_t t4_gpu_has_sm80_mma(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    if (!g_cuda.module_ready && g_cuda.last_ptx_path[0] != '\0') {
        (void)ensure_cuda_context_and_ptx(NULL);
    }
    int32_t v = (int32_t)g_cuda.has_sm80_mma;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return v;
}

T4_API int32_t t4_gpu_cc_major(void) {
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    if (!g_cuda.module_ready && g_cuda.last_ptx_path[0] != '\0') {
        (void)ensure_cuda_context_and_ptx(NULL);
    }
    int32_t v = (int32_t)g_cuda.cc_major;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return v;
}

static int32_t launch_cb_linear_raw_locked(
    CUdeviceptr d_cb,
    CUdeviceptr d_st,
    CUdeviceptr d_trp,
    CUdeviceptr d_tcol,
    CUdeviceptr d_tval,
    CUdeviceptr d_bias,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t num_steps,
    uint32_t scheme_bits,
    uint32_t tail_cols_is_u16,
    uint32_t has_bias,
    uint32_t num_drives,
    CUdeviceptr d_x,
    CUdeviceptr d_out,
    CUstream stream
) {
    if (m_rows == 0u || k_cols == 0u || num_drives == 0u || d_x == 0ULL || d_out == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    CUresult cr;
    if (num_drives <= 4u) {
        if (scheme_bits == 12u) {
            uint32_t rows_per_cta = (num_drives == 1u) ? ((m_rows >= 3072u) ? 32u : 16u) : 8u;
            uint32_t grid_x = (m_rows + rows_per_cta - 1u) / rows_per_cta;
            if (grid_x == 0u) grid_x = 1u;
            void *kargs[13] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb12_gemv, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        } else {
            uint32_t rows_per_cta = (num_drives == 1u)
                ? ((m_rows >= 8192u) ? 32u : ((m_rows >= 3072u) ? 16u : 8u))
                : ((m_rows >= 8192u) ? 16u : 8u);
            uint32_t grid_x = (m_rows + rows_per_cta - 1u) / rows_per_cta;
            if (grid_x == 0u) grid_x = 1u;
            void *kargs[15] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives,
                &scheme_bits, &tail_cols_is_u16, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb10_gemv, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        }
    } else if (g_cuda.has_sm80_mma) {
        uint32_t bn = (num_drives <= 16u) ? 16u : ((num_drives <= 32u) ? 32u : 64u);
        uint32_t blk_t = (num_drives > 32u) ? 256u : 128u;
        uint32_t tiles_m = (m_rows + 31u) / 32u;
        uint32_t tiles_n = (num_drives + bn - 1u) / bn;
        if (tiles_m == 0u) tiles_m = 1u;
        if (tiles_n == 0u) tiles_n = 1u;
        uint32_t gx = (tiles_n <= 65535u) ? tiles_m : (tiles_m * tiles_n);
        uint32_t gy = (tiles_n <= 65535u) ? tiles_n : 1u;
        if (scheme_bits == 12u) {
            void *kargs[13] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb12_mma_gemm_sm80, gx, gy, 1u, blk_t, 1u, 1u, 0u, stream, kargs, NULL
            );
        } else {
            void *kargs[15] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives,
                &scheme_bits, &tail_cols_is_u16, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb10_mma_gemm_sm80, gx, gy, 1u, blk_t, 1u, 1u, 0u, stream, kargs, NULL
            );
        }
    } else {
        uint32_t fused_swiglu = 0u;
        uint32_t tiles_m = (m_rows + 31u) / 32u;
        uint32_t tiles_n = (num_drives + 31u) / 32u;
        if (tiles_m == 0u) tiles_m = 1u;
        if (tiles_n == 0u) tiles_n = 1u;
        uint32_t gx = (tiles_n <= 65535u) ? tiles_m : (tiles_m * tiles_n);
        uint32_t gy = (tiles_n <= 65535u) ? tiles_n : 1u;
        if (scheme_bits == 12u) {
            void *kargs[14] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives, &has_bias, &fused_swiglu
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb12_tiled_gemm_sm70, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        } else {
            void *kargs[16] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives,
                &scheme_bits, &tail_cols_is_u16, &has_bias, &fused_swiglu
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb10_tiled_gemm_sm70, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        }
    }
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

static int32_t launch_cb_gated_mlp_raw_locked(
    CUdeviceptr d_cb,
    CUdeviceptr d_st,
    CUdeviceptr d_trp,
    CUdeviceptr d_tcol,
    CUdeviceptr d_tval,
    CUdeviceptr d_bias,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t num_steps,
    uint32_t scheme_bits,
    uint32_t tail_cols_is_u16,
    uint32_t has_bias,
    uint32_t num_drives,
    CUdeviceptr d_x,
    CUdeviceptr d_out,
    CUstream stream
) {
    if (m_rows == 0u || (m_rows & 1u) != 0u || k_cols == 0u || num_drives == 0u || d_x == 0ULL || d_out == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t inter_rows = m_rows >> 1;
    CUresult cr;
    if (num_drives <= 4u) {
        uint32_t ch_per_cta = (num_drives == 1u) ? 16u : 8u;
        uint32_t grid_x = (inter_rows + ch_per_cta - 1u) / ch_per_cta;
        if (grid_x == 0u) grid_x = 1u;
        if (scheme_bits == 12u) {
            void *kargs[13] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &inter_rows, &k_cols, &num_steps, &num_drives, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb12_gated_mlp_gemv, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        } else {
            void *kargs[15] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &inter_rows, &k_cols, &num_steps, &num_drives,
                &scheme_bits, &tail_cols_is_u16, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb10_gated_mlp_gemv, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        }
    } else if (g_cuda.has_sm80_mma) {
        uint32_t bn = (num_drives <= 16u) ? 16u : ((num_drives <= 32u) ? 32u : 64u);
        uint32_t blk_t = (num_drives > 32u) ? 256u : 128u;
        uint32_t tiles_m = (inter_rows + 15u) / 16u;
        uint32_t tiles_n = (num_drives + bn - 1u) / bn;
        if (tiles_m == 0u) tiles_m = 1u;
        if (tiles_n == 0u) tiles_n = 1u;
        uint32_t gx = (tiles_n <= 65535u) ? tiles_m : (tiles_m * tiles_n);
        uint32_t gy = (tiles_n <= 65535u) ? tiles_n : 1u;
        if (scheme_bits == 12u) {
            void *kargs[13] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &inter_rows, &k_cols, &num_steps, &num_drives, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb12_gated_mlp_mma_sm80, gx, gy, 1u, blk_t, 1u, 1u, 0u, stream, kargs, NULL
            );
        } else {
            void *kargs[15] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &inter_rows, &k_cols, &num_steps, &num_drives,
                &scheme_bits, &tail_cols_is_u16, &has_bias
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb10_gated_mlp_mma_sm80, gx, gy, 1u, blk_t, 1u, 1u, 0u, stream, kargs, NULL
            );
        }
    } else {
        uint32_t fused_swiglu = 1u;
        uint32_t tiles_m = (inter_rows + 15u) / 16u;
        uint32_t tiles_n = (num_drives + 31u) / 32u;
        if (tiles_m == 0u) tiles_m = 1u;
        if (tiles_n == 0u) tiles_n = 1u;
        uint32_t gx = (tiles_n <= 65535u) ? tiles_m : (tiles_m * tiles_n);
        uint32_t gy = (tiles_n <= 65535u) ? tiles_n : 1u;
        if (scheme_bits == 12u) {
            void *kargs[14] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives, &has_bias, &fused_swiglu
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb12_tiled_gemm_sm70, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        } else {
            void *kargs[16] = {
                &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_bias,
                &d_x, &d_out,
                &m_rows, &k_cols, &num_steps, &num_drives,
                &scheme_bits, &tail_cols_is_u16, &has_bias, &fused_swiglu
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_cb10_tiled_gemm_sm70, gx, gy, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
            );
        }
    }
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

static int32_t launch_cb_gather_rows_raw_locked(
    CUdeviceptr d_cb,
    CUdeviceptr d_st,
    CUdeviceptr d_trp,
    CUdeviceptr d_tcol,
    CUdeviceptr d_tval,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t num_steps,
    uint32_t scheme_bits,
    uint32_t tail_cols_is_u16,
    CUdeviceptr d_ids,
    uint32_t num_ids,
    int64_t row_offset,
    int64_t padding_idx,
    uint32_t total_vocab,
    CUdeviceptr d_out,
    CUstream stream
) {
    if (num_ids == 0u) return T4_OK;
    if (m_rows == 0u || k_cols == 0u || d_ids == 0ULL || d_out == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t grid_x = (num_ids + 7u) / 8u;
    if (grid_x == 0u) grid_x = 1u;
    CUresult cr;
    if (scheme_bits == 12u) {
        void *kargs[14] = {
            &d_cb, &d_st, &d_trp, &d_tcol, &d_tval,
            &d_ids, &d_out,
            &m_rows, &k_cols, &num_steps, &num_ids,
            &row_offset, &padding_idx, &total_vocab
        };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_cb12_gather_rows, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
        );
    } else {
        CUdeviceptr d_tcol16 = tail_cols_is_u16 ? d_tcol : 0ULL;
        CUdeviceptr d_tcol32 = tail_cols_is_u16 ? 0ULL : d_tcol;
        void *kargs[17] = {
            &d_cb, &d_st, &d_trp, &d_tcol16, &d_tcol32, &d_tval,
            &d_ids, &d_out,
            &scheme_bits, &tail_cols_is_u16,
            &m_rows, &k_cols, &num_steps, &num_ids,
            &row_offset, &padding_idx, &total_vocab
        };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_cb10_gather_rows, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
        );
    }
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

static int32_t launch_cb_unpack_raw_locked(
    CUdeviceptr d_cb,
    CUdeviceptr d_st,
    CUdeviceptr d_trp,
    CUdeviceptr d_tcol,
    CUdeviceptr d_tval,
    uint32_t m_rows,
    uint32_t k_cols,
    uint32_t num_steps,
    uint32_t scheme_bits,
    uint32_t tail_cols_is_u16,
    CUdeviceptr d_out,
    CUstream stream
) {
    if (m_rows == 0u || k_cols == 0u || d_out == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    uint32_t grid_x = (m_rows + 7u) / 8u;
    if (grid_x == 0u) grid_x = 1u;
    CUresult cr;
    if (scheme_bits == 12u) {
        void *kargs[9] = {
            &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_out,
            &m_rows, &k_cols, &num_steps
        };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_cb12_unpack, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
        );
    } else {
        void *kargs[11] = {
            &d_cb, &d_st, &d_trp, &d_tcol, &d_tval, &d_out,
            &m_rows, &k_cols, &num_steps, &scheme_bits, &tail_cols_is_u16
        };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_cb10_unpack, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, stream, kargs, NULL
        );
    }
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

/* ---------------- `Cb12GpuPlan` New Launchers (`B >= 5` GEMM, Fused MLP, Row Gather) ---------------- */

T4_API int32_t t4_gpu_cb12_gemm_dev(
    const Cb12GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp || num_drives == 0u || d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_linear_raw_locked(
        gp->d_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col_u32,
        gp->d_tail_val_u16, gp->d_bias_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, 12u, 0u, gp->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb12_gated_mlp_dev(
    const Cb12GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp || num_drives == 0u || d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_gated_mlp_raw_locked(
        gp->d_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col_u32,
        gp->d_tail_val_u16, gp->d_bias_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, 12u, 0u, gp->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb12_gather_rows_dev(
    const Cb12GpuPlan *gp,
    uint64_t d_ids_i64,
    uint32_t num_ids,
    int64_t row_offset,
    int64_t padding_idx,
    uint32_t total_vocab,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp) return T4_ERR_BAD_ARGUMENT;
    if (num_ids == 0u) return T4_OK;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_gather_rows_raw_locked(
        gp->d_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col_u32,
        gp->d_tail_val_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, 12u, 0u,
        (CUdeviceptr)d_ids_i64, num_ids, row_offset, padding_idx, total_vocab,
        (CUdeviceptr)d_out_bf16, (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

/* ---------------- Resident `Cb10GpuPlan` (`cb10` / `cb11` Sign-Split Codebooks) ---------------- */

typedef struct Cb10GpuPlan {
    uint32_t    m_rows;
    uint32_t    k_cols;
    uint32_t    num_steps;
    uint32_t    scheme_bits;
    uint32_t    codebook_capacity;
    uint32_t    stripe_words_per_step;
    uint32_t    tail_nnz;
    uint32_t    tail_cols_is_u16;
    uint32_t    has_bias;
    uint32_t    pad0;
    uint64_t    vram_bytes;
    CUdeviceptr d_mag_codebook_u16;
    CUdeviceptr d_packed_u32;
    CUdeviceptr d_tail_row_ptr;
    CUdeviceptr d_tail_col;
    CUdeviceptr d_tail_val_u16;
    CUdeviceptr d_bias_u16;
} Cb10GpuPlan;

T4_API void t4_gpu_cb10_plan_destroy(Cb10GpuPlan *gp) {
    if (!gp) return;
    if (g_cuda.loaded && g_cuda.cuMemFree) {
        if (gp->d_mag_codebook_u16) g_cuda.cuMemFree(gp->d_mag_codebook_u16);
        if (gp->d_packed_u32)       g_cuda.cuMemFree(gp->d_packed_u32);
        if (gp->d_tail_row_ptr)     g_cuda.cuMemFree(gp->d_tail_row_ptr);
        if (gp->d_tail_col)         g_cuda.cuMemFree(gp->d_tail_col);
        if (gp->d_tail_val_u16)     g_cuda.cuMemFree(gp->d_tail_val_u16);
        if (gp->d_bias_u16)         g_cuda.cuMemFree(gp->d_bias_u16);
    }
    free(gp);
}

T4_API uint64_t t4_gpu_cb10_plan_vram_bytes(const Cb10GpuPlan *gp) {
    return gp ? gp->vram_bytes : 0ULL;
}

T4_API uint64_t t4_gpu_cb10_plan_bias_devptr(const Cb10GpuPlan *gp) {
    return (gp && gp->has_bias) ? (uint64_t)gp->d_bias_u16 : 0ULL;
}

T4_API uint32_t t4_gpu_cb10_plan_scheme_bits(const Cb10GpuPlan *gp) {
    return gp ? gp->scheme_bits : 0u;
}

T4_API int32_t t4_gpu_cb10_plan_upload(
    const Cb10Plan *cpu_plan,
    const char *ptx_path,
    Cb10GpuPlan **out_gp
) {
    if (!cpu_plan || !out_gp) return T4_ERR_BAD_ARGUMENT;
    *out_gp = NULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (st != T4_OK) return st;

    Cb10DeviceView vw;
    if (rust_cb10_plan_get_device_view(cpu_plan, &vw) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }

    Cb10GpuPlan *gp = (Cb10GpuPlan *)calloc(1u, sizeof(Cb10GpuPlan));
    if (!gp) return T4_ERR_ALLOCATION_FAILED;
    gp->m_rows = vw.m_rows;
    gp->k_cols = vw.k_cols;
    gp->num_steps = vw.num_steps;
    gp->scheme_bits = vw.scheme_bits;
    gp->codebook_capacity = vw.codebook_capacity;
    gp->stripe_words_per_step = vw.stripe_words_per_step;
    gp->tail_nnz = vw.tail_nnz;
    gp->tail_cols_is_u16 = vw.tail_cols_is_u16;
    gp->has_bias = vw.has_bias;

    size_t cb_bytes = (size_t)vw.codebook_capacity * sizeof(uint16_t);
    size_t stripes_bytes = (size_t)(vw.packed_stripes_len_u32 > 0ULL ? vw.packed_stripes_len_u32 : 1ULL) * sizeof(uint32_t);
    size_t trp_bytes = ((size_t)vw.m_rows + 1u) * sizeof(uint32_t);
    size_t col_elem_bytes = vw.tail_cols_is_u16 ? sizeof(uint16_t) : sizeof(uint32_t);
    size_t tcol_bytes = (size_t)(vw.tail_nnz > 0u ? vw.tail_nnz : 1u) * col_elem_bytes;
    size_t tval_bytes = (size_t)(vw.tail_nnz > 0u ? vw.tail_nnz : 1u) * sizeof(uint16_t);
    size_t bias_bytes = vw.has_bias ? ((size_t)vw.m_rows * sizeof(uint16_t)) : 0u;

    CUresult cr = g_cuda.cuMemAlloc(&gp->d_mag_codebook_u16, cb_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemcpyHtoD(gp->d_mag_codebook_u16, vw.mag_codebook_u16_ptr, cb_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }

    cr = g_cuda.cuMemAlloc(&gp->d_packed_u32, stripes_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.packed_stripes_len_u32 > 0ULL) {
        cr = g_cuda.cuMemcpyHtoD(gp->d_packed_u32, vw.packed_stripes_u32_ptr, stripes_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    cr = g_cuda.cuMemAlloc(&gp->d_tail_row_ptr, trp_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemcpyHtoD(gp->d_tail_row_ptr, vw.tail_row_ptr, trp_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }

    cr = g_cuda.cuMemAlloc(&gp->d_tail_col, tcol_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    cr = g_cuda.cuMemAlloc(&gp->d_tail_val_u16, tval_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.tail_nnz > 0u) {
        const void *src_col = vw.tail_cols_is_u16 ? (const void *)vw.tail_col_u16_ptr : (const void *)vw.tail_col_u32_ptr;
        cr = g_cuda.cuMemcpyHtoD(gp->d_tail_col, src_col, (size_t)vw.tail_nnz * col_elem_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
        cr = g_cuda.cuMemcpyHtoD(gp->d_tail_val_u16, vw.tail_val_u16_ptr, (size_t)vw.tail_nnz * sizeof(uint16_t));
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    if (vw.has_bias) {
        cr = g_cuda.cuMemAlloc(&gp->d_bias_u16, bias_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
        cr = g_cuda.cuMemcpyHtoD(gp->d_bias_u16, vw.bias_u16_ptr, bias_bytes);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_cb10_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    gp->vram_bytes = (uint64_t)cb_bytes
        + (uint64_t)(vw.packed_stripes_len_u32 * sizeof(uint32_t))
        + (uint64_t)trp_bytes
        + (uint64_t)((size_t)vw.tail_nnz * (col_elem_bytes + sizeof(uint16_t)))
        + (uint64_t)bias_bytes;
    *out_gp = gp;
    return T4_OK;
}

T4_API int32_t t4_gpu_cb10_gemv_dev(
    const Cb10GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp || num_drives == 0u || num_drives > 4u || d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_linear_raw_locked(
        gp->d_mag_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col,
        gp->d_tail_val_u16, gp->d_bias_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, gp->scheme_bits, gp->tail_cols_is_u16, gp->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb10_gemm_dev(
    const Cb10GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp || num_drives == 0u || d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_linear_raw_locked(
        gp->d_mag_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col,
        gp->d_tail_val_u16, gp->d_bias_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, gp->scheme_bits, gp->tail_cols_is_u16, gp->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb10_gated_mlp_dev(
    const Cb10GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp || num_drives == 0u || d_x_bf16 == 0ULL || d_out_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_gated_mlp_raw_locked(
        gp->d_mag_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col,
        gp->d_tail_val_u16, gp->d_bias_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, gp->scheme_bits, gp->tail_cols_is_u16, gp->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb10_gather_rows_dev(
    const Cb10GpuPlan *gp,
    uint64_t d_ids_i64,
    uint32_t num_ids,
    int64_t row_offset,
    int64_t padding_idx,
    uint32_t total_vocab,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!gp) return T4_ERR_BAD_ARGUMENT;
    if (num_ids == 0u) return T4_OK;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_gather_rows_raw_locked(
        gp->d_mag_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col,
        gp->d_tail_val_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, gp->scheme_bits, gp->tail_cols_is_u16,
        (CUdeviceptr)d_ids_i64, num_ids, row_offset, padding_idx, total_vocab,
        (CUdeviceptr)d_out_bf16, (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb10_unpack_dev(
    const Cb10GpuPlan *gp,
    uint64_t d_out_w_bf16,
    uint64_t stream_handle
) {
    if (!gp || d_out_w_bf16 == 0ULL) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_unpack_raw_locked(
        gp->d_mag_codebook_u16, gp->d_packed_u32, gp->d_tail_row_ptr, gp->d_tail_col,
        gp->d_tail_val_u16,
        gp->m_rows, gp->k_cols, gp->num_steps, gp->scheme_bits, gp->tail_cols_is_u16,
        (CUdeviceptr)d_out_w_bf16, (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb10_unpack_rows_dev(
    const Cb10GpuPlan *gp,
    uint32_t row_start,
    uint32_t row_count,
    uint64_t d_out_w_bf16,
    uint64_t stream_handle
) {
    if (!gp || row_start > gp->m_rows || row_count > (gp->m_rows - row_start)) {
        return T4_ERR_BAD_ARGUMENT;
    }
    if (row_count == 0u) {
        return T4_OK;
    }
    if (d_out_w_bf16 == 0ULL) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    uint64_t step_words = (gp->scheme_bits == 11u) ? 88ULL : 80ULL;
    CUdeviceptr d_st = gp->d_packed_u32
        + (CUdeviceptr)((uint64_t)row_start * (uint64_t)gp->num_steps * step_words * sizeof(uint32_t));
    CUdeviceptr d_trp = gp->d_tail_row_ptr
        + (CUdeviceptr)((uint64_t)row_start * sizeof(uint32_t));
    int32_t rc = launch_cb_unpack_raw_locked(
        gp->d_mag_codebook_u16, d_st, d_trp, gp->d_tail_col,
        gp->d_tail_val_u16,
        row_count, gp->k_cols, gp->num_steps, gp->scheme_bits, gp->tail_cols_is_u16,
        (CUdeviceptr)d_out_w_bf16, (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

/* ---------------- Staged Double-Buffered Auto-Streamer Direct Launchers ---------------- */

T4_API int32_t t4_gpu_cb_staged_linear_dev(
    const CbStagedDevicePtrs *ptrs,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!ptrs) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_linear_raw_locked(
        (CUdeviceptr)ptrs->d_codebook_u16,
        (CUdeviceptr)ptrs->d_packed_u32,
        (CUdeviceptr)ptrs->d_tail_row_ptr,
        (CUdeviceptr)ptrs->d_tail_col,
        (CUdeviceptr)ptrs->d_tail_val_u16,
        (CUdeviceptr)ptrs->d_bias_u16,
        ptrs->m_rows, ptrs->k_cols, ptrs->num_steps,
        ptrs->scheme_bits, ptrs->tail_cols_is_u16, ptrs->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb_staged_gated_mlp_dev(
    const CbStagedDevicePtrs *ptrs,
    uint32_t num_drives,
    uint64_t d_x_bf16,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!ptrs) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_gated_mlp_raw_locked(
        (CUdeviceptr)ptrs->d_codebook_u16,
        (CUdeviceptr)ptrs->d_packed_u32,
        (CUdeviceptr)ptrs->d_tail_row_ptr,
        (CUdeviceptr)ptrs->d_tail_col,
        (CUdeviceptr)ptrs->d_tail_val_u16,
        (CUdeviceptr)ptrs->d_bias_u16,
        ptrs->m_rows, ptrs->k_cols, ptrs->num_steps,
        ptrs->scheme_bits, ptrs->tail_cols_is_u16, ptrs->has_bias,
        num_drives, (CUdeviceptr)d_x_bf16, (CUdeviceptr)d_out_bf16,
        (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb_staged_gather_rows_dev(
    const CbStagedDevicePtrs *ptrs,
    uint64_t d_ids_i64,
    uint32_t num_ids,
    int64_t row_offset,
    int64_t padding_idx,
    uint32_t total_vocab,
    uint64_t d_out_bf16,
    uint64_t stream_handle
) {
    if (!ptrs) return T4_ERR_BAD_ARGUMENT;
    if (num_ids == 0u) return T4_OK;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_gather_rows_raw_locked(
        (CUdeviceptr)ptrs->d_codebook_u16,
        (CUdeviceptr)ptrs->d_packed_u32,
        (CUdeviceptr)ptrs->d_tail_row_ptr,
        (CUdeviceptr)ptrs->d_tail_col,
        (CUdeviceptr)ptrs->d_tail_val_u16,
        ptrs->m_rows, ptrs->k_cols, ptrs->num_steps,
        ptrs->scheme_bits, ptrs->tail_cols_is_u16,
        (CUdeviceptr)d_ids_i64, num_ids, row_offset, padding_idx, total_vocab,
        (CUdeviceptr)d_out_bf16, (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

T4_API int32_t t4_gpu_cb_staged_unpack_dev(
    const CbStagedDevicePtrs *ptrs,
    uint64_t d_out_w_bf16,
    uint64_t stream_handle
) {
    if (!ptrs || d_out_w_bf16 == 0ULL) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    int32_t rc = launch_cb_unpack_raw_locked(
        (CUdeviceptr)ptrs->d_codebook_u16,
        (CUdeviceptr)ptrs->d_packed_u32,
        (CUdeviceptr)ptrs->d_tail_row_ptr,
        (CUdeviceptr)ptrs->d_tail_col,
        (CUdeviceptr)ptrs->d_tail_val_u16,
        ptrs->m_rows, ptrs->k_cols, ptrs->num_steps,
        ptrs->scheme_bits, ptrs->tail_cols_is_u16,
        (CUdeviceptr)d_out_w_bf16, (CUstream)(uintptr_t)stream_handle
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    return rc;
}

/* ---------------- Single-CTA `.shared`-SRAM Fused 2D-FFT `BCCB` Launchers ---------------- */

T4_API int32_t t4_gpu_bccb_2d_fused_bf16_dev(
    uint64_t d_x_bf16,
    uint64_t d_dft1_cs,
    uint64_t d_dft2_cs,
    uint64_t d_h_ri,
    uint64_t d_post_scale,
    uint64_t d_bias_f32,
    uint64_t d_out_bf16,
    uint32_t n1,
    uint32_t n2,
    uint32_t num_drives,
    const char *ptx_path,
    uint64_t stream_handle
) {
    if (num_drives == 0u) return T4_OK;
    if (d_x_bf16 == 0ULL || d_dft1_cs == 0ULL || d_dft2_cs == 0ULL || d_h_ri == 0ULL ||
        d_out_bf16 == 0ULL || n1 == 0u || n2 < 4u || (n2 & 1u) != 0u || (n1 * n2) > 4096u) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUdeviceptr dx = (CUdeviceptr)d_x_bf16;
    CUdeviceptr dc1 = (CUdeviceptr)d_dft1_cs;
    CUdeviceptr dc2 = (CUdeviceptr)d_dft2_cs;
    CUdeviceptr dh = (CUdeviceptr)d_h_ri;
    CUdeviceptr dps = (CUdeviceptr)d_post_scale;
    CUdeviceptr db = (CUdeviceptr)d_bias_f32;
    CUdeviceptr dout = (CUdeviceptr)d_out_bf16;
    uint32_t gx = (num_drives <= 65535u) ? num_drives : 65535u;
    void *kargs[10] = {
        &dx, &dc1, &dc2, &dh, &dps, &db, &dout, &n1, &n2, &num_drives
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_bccb_2d_fused_bf16, gx, 1u, 1u, 256u, 1u, 1u, 0u,
        (CUstream)(uintptr_t)stream_handle, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_bccb_2d_fused_f32_dev(
    uint64_t d_x_f32,
    uint64_t d_dft1_cs,
    uint64_t d_dft2_cs,
    uint64_t d_h_ri,
    uint64_t d_post_scale,
    uint64_t d_bias_f32,
    uint64_t d_out_f32,
    uint32_t n1,
    uint32_t n2,
    uint32_t num_drives,
    const char *ptx_path,
    uint64_t stream_handle
) {
    if (num_drives == 0u) return T4_OK;
    if (d_x_f32 == 0ULL || d_dft1_cs == 0ULL || d_dft2_cs == 0ULL || d_h_ri == 0ULL ||
        d_out_f32 == 0ULL || n1 == 0u || n2 < 4u || (n2 & 1u) != 0u || (n1 * n2) > 4096u) {
        return T4_ERR_BAD_ARGUMENT;
    }
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUdeviceptr dx = (CUdeviceptr)d_x_f32;
    CUdeviceptr dc1 = (CUdeviceptr)d_dft1_cs;
    CUdeviceptr dc2 = (CUdeviceptr)d_dft2_cs;
    CUdeviceptr dh = (CUdeviceptr)d_h_ri;
    CUdeviceptr dps = (CUdeviceptr)d_post_scale;
    CUdeviceptr db = (CUdeviceptr)d_bias_f32;
    CUdeviceptr dout = (CUdeviceptr)d_out_f32;
    uint32_t gx = (num_drives <= 65535u) ? num_drives : 65535u;
    void *kargs[10] = {
        &dx, &dc1, &dc2, &dh, &dps, &db, &dout, &n1, &n2, &num_drives
    };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_bccb_2d_fused_f32, gx, 1u, 1u, 256u, 1u, 1u, 0u,
        (CUstream)(uintptr_t)stream_handle, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

/* ---------------- GPU Exact `i576` (`Z * 2^-266`) Dyadic Residual Launchers ---------------- */

static uint32_t i576_grid_for_count(uint64_t count) {
    uint64_t blocks = (count + 255ULL) / 256ULL;
    if (blocks == 0ULL) return 1u;
    if (blocks > 65535ULL) return 65535u;
    return (uint32_t)blocks;
}

T4_API int32_t t4_gpu_i576_add_bf16_dev(
    uint64_t d_acc_i576,
    uint64_t d_bf16_words,
    uint64_t count,
    uint32_t accumulate,
    const char *ptx_path,
    uint64_t stream_handle
) {
    if (count == 0ULL) return T4_OK;
    if (d_acc_i576 == 0ULL || d_bf16_words == 0ULL) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUdeviceptr d_acc = (CUdeviceptr)d_acc_i576;
    CUdeviceptr d_bf = (CUdeviceptr)d_bf16_words;
    uint32_t gx = i576_grid_for_count(count);
    void *kargs[4] = { &d_acc, &d_bf, &count, &accumulate };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_i576_add_bf16, gx, 1u, 1u, 256u, 1u, 1u, 0u,
        (CUstream)(uintptr_t)stream_handle, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_i576_add_inplace_dev(
    uint64_t d_dst_i576,
    uint64_t d_src_i576,
    uint64_t count,
    const char *ptx_path,
    uint64_t stream_handle
) {
    if (count == 0ULL) return T4_OK;
    if (d_dst_i576 == 0ULL || d_src_i576 == 0ULL) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUdeviceptr d_dst = (CUdeviceptr)d_dst_i576;
    CUdeviceptr d_src = (CUdeviceptr)d_src_i576;
    uint32_t gx = i576_grid_for_count(count);
    void *kargs[3] = { &d_dst, &d_src, &count };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_i576_add_inplace, gx, 1u, 1u, 256u, 1u, 1u, 0u,
        (CUstream)(uintptr_t)stream_handle, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_project_i576_to_bf16_dev(
    uint64_t d_acc_i576,
    uint64_t d_out_bf16,
    uint64_t count,
    const char *ptx_path,
    uint64_t stream_handle
) {
    if (count == 0ULL) return T4_OK;
    if (d_acc_i576 == 0ULL || d_out_bf16 == 0ULL) return T4_ERR_BAD_ARGUMENT;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    CUdeviceptr d_acc = (CUdeviceptr)d_acc_i576;
    CUdeviceptr d_out = (CUdeviceptr)d_out_bf16;
    uint32_t gx = i576_grid_for_count(count);
    void *kargs[3] = { &d_acc, &d_out, &count };
    CUresult cr = g_cuda.cuLaunchKernel(
        g_cuda.fn_i576_project_bf16, gx, 1u, 1u, 256u, 1u, 1u, 0u,
        (CUstream)(uintptr_t)stream_handle, kargs, NULL
    );
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (cr != 0) {
        g_cuda.last_err = cr;
        return T4_ERR_CUDA;
    }
    return T4_OK;
}

T4_API int32_t t4_gpu_execute_exact_i576_dev(
    const T4GpuPlan *gp,
    uint32_t num_drives,
    uint64_t d_drives_bf16,
    const uint64_t *d_bank_acc_i576,
    const uint64_t *d_bank_biases,
    uint32_t accumulate,
    uint64_t cuda_stream_handle
) {
    if (!gp || num_drives == 0u || d_drives_bf16 == 0ULL || !d_bank_acc_i576) {
        return T4_ERR_BAD_ARGUMENT;
    }
    for (uint32_t bi = 0u; bi < gp->num_banks; bi++) {
        if (gp->banks[bi].num_rows > 0u && d_bank_acc_i576[bi] == 0ULL) {
            return T4_ERR_BAD_ARGUMENT;
        }
        if (gp->has_affine_bias && d_bank_biases != NULL && d_bank_biases[bi] != 0ULL) {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    CUstream stream = (CUstream)(uintptr_t)cuda_stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t ctx_rc = ensure_cuda_context_and_ptx(NULL);
    if (ctx_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ctx_rc;
    }
    order_workspace_across_streams_locked(stream);

    uint32_t max_stride = (num_drives == 1u) ? 1u
        : ((num_drives <= 4u) ? 4u : ((num_drives <= 8u) ? 8u : ((num_drives <= 16u) ? 16u : 32u)));
    int32_t ws_rc = ensure_gpu_workspace_locked(gp->num_blocks4, max_stride);
    if (ws_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ws_rc;
    }

    uint32_t cols_packed = gp->columns | (gp->has_affine_bias ? T4_COL_FLAG_AFFINE_BIAS : 0u);
    uint32_t nb4 = gp->num_blocks4;
    uint32_t is_u16 = gp->slots_is_u16;
    uint32_t max_extra = gp->max_nonempty_row_extra;
    CUdeviceptr d_rows = gp->d_rows;
    CUdeviceptr d_planes = gp->d_planes;
    CUdeviceptr d_s16 = gp->d_slots_u16;
    CUdeviceptr d_s32 = gp->d_slots_u32;
    CUdeviceptr ws_s_min = g_cuda.ws_s_min;
    CUdeviceptr ws_mag = g_cuda.ws_mag_bits;
    CUdeviceptr ws_flg = g_cuda.ws_flags;
    CUdeviceptr ws_any_wide = g_cuda.ws_flags + 128ULL;
    CUdeviceptr ws_tbl = g_cuda.ws_t4_panel;

    for (uint32_t d0 = 0u; d0 < num_drives; d0 += 32u) {
        uint32_t pw = ((num_drives - d0) < 32u) ? (num_drives - d0) : 32u;
        uint32_t pw_shift = (pw == 1u) ? 0u
            : ((pw <= 4u) ? 2u : ((pw <= 8u) ? 3u : ((pw <= 16u) ? 4u : 5u)));

        void *scan_args[9] = {
            &d_drives_bf16, &cols_packed, &d0, &pw, &max_extra,
            &ws_s_min, &ws_mag, &ws_flg, &ws_any_wide
        };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_scan_drives, 1u, 1u, 1u, pw * 32u, 1u, 1u, 0u, stream, scan_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }

        uint32_t total_tbl_threads = nb4 << pw_shift;
        uint32_t tbl_grid = (total_tbl_threads + 127u) / 128u;
        if (tbl_grid == 0u) tbl_grid = 1u;
        void *tbl_args[9] = {
            &d_drives_bf16, &cols_packed, &nb4, &d0, &pw, &pw_shift,
            &ws_s_min, &ws_flg, &ws_tbl
        };
        cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_build_table, tbl_grid, 1u, 1u, 128u, 1u, 1u, 0u, stream, tbl_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }

        for (uint32_t b_chunk = 0u; b_chunk < gp->num_banks; b_chunk += 3u) {
            uint32_t nb_here = ((gp->num_banks - b_chunk) < 3u) ? (gp->num_banks - b_chunk) : 3u;
            uint32_t row_base = gp->banks[b_chunk].row_start;
            uint32_t m0 = gp->banks[b_chunk].num_rows;
            uint32_t m1 = (nb_here >= 2u) ? gp->banks[b_chunk + 1u].num_rows : 0u;
            uint32_t m2 = (nb_here >= 3u) ? gp->banks[b_chunk + 2u].num_rows : 0u;
            uint32_t b0_end = m0;
            uint32_t b1_end = m0 + m1;
            uint32_t b2_end = m0 + m1 + m2;
            uint32_t row_limit = row_base + b2_end;
            if (b2_end == 0u) continue;

            CUdeviceptr acc0 = (CUdeviceptr)d_bank_acc_i576[b_chunk];
            CUdeviceptr acc1 = (nb_here >= 2u) ? (CUdeviceptr)d_bank_acc_i576[b_chunk + 1u] : 0ULL;
            CUdeviceptr acc2 = (nb_here >= 3u) ? (CUdeviceptr)d_bank_acc_i576[b_chunk + 2u] : 0ULL;
            CUdeviceptr bias0 = (d_bank_biases != NULL) ? (CUdeviceptr)d_bank_biases[b_chunk] : 0ULL;
            CUdeviceptr bias1 = (d_bank_biases != NULL && nb_here >= 2u) ? (CUdeviceptr)d_bank_biases[b_chunk + 1u] : 0ULL;
            CUdeviceptr bias2 = (d_bank_biases != NULL && nb_here >= 3u) ? (CUdeviceptr)d_bank_biases[b_chunk + 2u] : 0ULL;

            uint32_t total_work = b2_end * 32u;
            uint32_t grid_panel = (total_work + 127u) / 128u;
            if (grid_panel == 0u) grid_panel = 1u;
            void *fold_args[25] = {
                &d_rows, &d_planes, &d_s16, &d_s32, &is_u16, &nb4,
                &row_base, &row_limit, &d0, &pw, &pw_shift,
                &ws_s_min, &ws_mag, &ws_flg, &ws_tbl,
                &accumulate,
                &b0_end, &b1_end, &b2_end,
                &acc0, &acc1, &acc2,
                &bias0, &bias1, &bias2
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_t4_fold_to_i576, grid_panel, 1u, 1u, 128u, 1u, 1u, 0u, stream, fold_args, NULL
            );
            if (cr != 0) {
                g_cuda.last_err = cr;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }

            uint32_t fb_work = b2_end * pw;
            uint32_t fb_grid = (fb_work + 127u) / 128u;
            if (fb_grid == 0u) fb_grid = 1u;
            void *fb_args[23] = {
                &ws_any_wide,
                &d_rows, &d_planes, &d_s16, &d_s32, &is_u16, &cols_packed,
                &row_base, &row_limit, &d0, &pw,
                &d_drives_bf16, &ws_flg,
                &accumulate,
                &b0_end, &b1_end, &b2_end,
                &acc0, &acc1, &acc2,
                &bias0, &bias1, &bias2
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_t4_fold_full576_to_i576_fb, fb_grid, 1u, 1u, 128u, 1u, 1u, 0u, stream, fb_args, NULL
            );
            if (cr != 0) {
                g_cuda.last_err = cr;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        }
    }

    g_cuda.ws_last_stream = stream;
    g_cuda.ws_has_last_stream = 1;
    g_cuda.ws_event_recorded = 0;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return T4_OK;
}

/* ---------------- GPU `K64 CSD-Horner-T5` 5-Column Integer Engine ---------------- */

typedef struct T5GpuPlan {
    uint32_t    num_banks;
    uint32_t    total_rows;
    uint32_t    n_inner;
    uint32_t    num_blocks5;
    uint32_t    max_a_bits;
    uint32_t    num_planes;
    uint32_t    num_entries;
    uint32_t    offset_bytes;
    uint32_t    subpanel_blocks;
    uint32_t    num_subpanels;
    int64_t     denominator;
    uint64_t    vram_bytes;
    T5BankDesc *banks;
    CUdeviceptr d_rows;
    CUdeviceptr d_planes;
    CUdeviceptr d_offsets16;
    CUdeviceptr d_offsets32;
    CUdeviceptr d_offsets64;
    CUdeviceptr d_subpanel_pos;
    CUdeviceptr d_subpanel_neg;
    CUdeviceptr d_subpanel_row_start;
} T5GpuPlan;

static int ensure_t5_workspace_locked(uint32_t total_blocks, uint32_t max_pw_stride) {
    size_t req_bytes = (size_t)total_blocks * 122u * (size_t)max_pw_stride * sizeof(int64_t);
    if (req_bytes < 4096u) req_bytes = 4096u;
    if (g_cuda.ws_t5_table_bytes < req_bytes) {
        if (g_cuda.ws_t5_table != 0ULL) {
            sync_last_stream_or_ctx_locked();
            g_cuda.cuMemFree(g_cuda.ws_t5_table);
            g_cuda.ws_t5_table = 0ULL;
            g_cuda.ws_t5_table_bytes = 0u;
        }
        CUresult cr = g_cuda.cuMemAlloc(&g_cuda.ws_t5_table, req_bytes);
        if (cr != 0) {
            g_cuda.last_err = cr;
            return T4_ERR_CUDA;
        }
        g_cuda.ws_t5_table_bytes = req_bytes;
    }
    return T4_OK;
}

T4_API void t4_gpu_t5_plan_destroy(T5GpuPlan *gp) {
    if (!gp) return;
    if (g_cuda.loaded && g_cuda.cuMemFree) {
        if (gp->d_rows)               g_cuda.cuMemFree(gp->d_rows);
        if (gp->d_planes)             g_cuda.cuMemFree(gp->d_planes);
        if (gp->d_offsets16)          g_cuda.cuMemFree(gp->d_offsets16);
        if (gp->d_offsets32)          g_cuda.cuMemFree(gp->d_offsets32);
        if (gp->d_offsets64)          g_cuda.cuMemFree(gp->d_offsets64);
        if (gp->d_subpanel_pos)       g_cuda.cuMemFree(gp->d_subpanel_pos);
        if (gp->d_subpanel_neg)       g_cuda.cuMemFree(gp->d_subpanel_neg);
        if (gp->d_subpanel_row_start) g_cuda.cuMemFree(gp->d_subpanel_row_start);
    }
    free(gp->banks);
    free(gp);
}

T4_API uint64_t t4_gpu_t5_plan_vram_bytes(const T5GpuPlan *gp) {
    return gp ? gp->vram_bytes : 0ULL;
}

T4_API int32_t t4_gpu_t5_plan_upload(
    const CsdHornerT5RustPlan *cpu_plan,
    const char *ptx_path,
    T5GpuPlan **out_gp
) {
    if (!cpu_plan || !out_gp) return T4_ERR_BAD_ARGUMENT;
    *out_gp = NULL;

    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(ptx_path);
    t4_mutex_unlock(&g_cuda.ws_cs);
    if (st != T4_OK) return st;

    T5DeviceView vw;
    if (rust_t5_plan_get_device_view(cpu_plan, &vw) != T4_OK) {
        return T4_ERR_BAD_ARGUMENT;
    }

    T5GpuPlan *gp = (T5GpuPlan *)calloc(1u, sizeof(T5GpuPlan));
    if (!gp) return T4_ERR_ALLOCATION_FAILED;
    gp->banks = (T5BankDesc *)malloc((size_t)(vw.num_banks > 0u ? vw.num_banks : 1u) * sizeof(T5BankDesc));
    if (!gp->banks) { free(gp); return T4_ERR_ALLOCATION_FAILED; }
    if (vw.num_banks > 0u && vw.banks_ptr != NULL) {
        memcpy(gp->banks, vw.banks_ptr, (size_t)vw.num_banks * sizeof(T5BankDesc));
    }

    gp->num_banks = vw.num_banks;
    gp->total_rows = vw.total_rows;
    gp->n_inner = vw.n_inner;
    gp->num_blocks5 = vw.num_blocks5;
    gp->max_a_bits = vw.max_a_bits;
    gp->num_planes = vw.num_planes;
    gp->num_entries = vw.num_entries;
    gp->offset_bytes = vw.offset_bytes;
    gp->subpanel_blocks = vw.subpanel_blocks;
    gp->num_subpanels = vw.num_subpanels;
    gp->denominator = vw.denominator;

    size_t rows_bytes = (size_t)(vw.total_rows > 0u ? vw.total_rows : 1u) * sizeof(T5RowDesc);
    size_t planes_bytes = (size_t)(vw.num_planes > 0u ? vw.num_planes : 1u) * sizeof(T5PlaneDesc);
    size_t entries_cnt = (size_t)(vw.num_entries > 0u ? vw.num_entries : 1u);
    size_t off_elem = (vw.offset_bytes == 2u) ? 2u : ((vw.offset_bytes == 4u) ? 4u : 8u);
    size_t off_bytes = entries_cnt * off_elem;

    CUresult cr = g_cuda.cuMemAlloc(&gp->d_rows, rows_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.total_rows > 0u && vw.rows_ptr) {
        cr = g_cuda.cuMemcpyHtoD(gp->d_rows, vw.rows_ptr, (size_t)vw.total_rows * sizeof(T5RowDesc));
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    cr = g_cuda.cuMemAlloc(&gp->d_planes, planes_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.num_planes > 0u && vw.planes_ptr) {
        cr = g_cuda.cuMemcpyHtoD(gp->d_planes, vw.planes_ptr, (size_t)vw.num_planes * sizeof(T5PlaneDesc));
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    CUdeviceptr *dst_off = (vw.offset_bytes == 2u)
        ? &gp->d_offsets16
        : ((vw.offset_bytes == 4u) ? &gp->d_offsets32 : &gp->d_offsets64);
    const void *src_off = (vw.offset_bytes == 2u)
        ? (const void *)vw.offsets16_ptr
        : ((vw.offset_bytes == 4u) ? (const void *)vw.offsets32_ptr : (const void *)vw.offsets64_ptr);
    cr = g_cuda.cuMemAlloc(dst_off, off_bytes);
    if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
    if (vw.num_entries > 0u && src_off) {
        cr = g_cuda.cuMemcpyHtoD(*dst_off, src_off, (size_t)vw.num_entries * off_elem);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
    }

    uint64_t total_vram = (uint64_t)((size_t)vw.total_rows * sizeof(T5RowDesc))
        + (uint64_t)((size_t)vw.num_planes * sizeof(T5PlaneDesc))
        + (uint64_t)((size_t)vw.num_entries * off_elem);

    if (vw.num_subpanels > 0u) {
        size_t sp_pn_len = (size_t)vw.num_subpanels * (size_t)vw.num_planes;
        size_t sp_pn_alloc = (sp_pn_len > 0u ? sp_pn_len : 1u) * sizeof(uint8_t);
        size_t sp_rs_len = (size_t)vw.num_subpanels * (size_t)vw.total_rows;
        size_t sp_rs_alloc = (sp_rs_len > 0u ? sp_rs_len : 1u) * sizeof(uint32_t);

        cr = g_cuda.cuMemAlloc(&gp->d_subpanel_pos, sp_pn_alloc);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
        cr = g_cuda.cuMemAlloc(&gp->d_subpanel_neg, sp_pn_alloc);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
        cr = g_cuda.cuMemAlloc(&gp->d_subpanel_row_start, sp_rs_alloc);
        if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }

        if (sp_pn_len > 0u && vw.subpanel_positive_ptr && vw.subpanel_negative_ptr) {
            cr = g_cuda.cuMemcpyHtoD(gp->d_subpanel_pos, vw.subpanel_positive_ptr, sp_pn_len);
            if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
            cr = g_cuda.cuMemcpyHtoD(gp->d_subpanel_neg, vw.subpanel_negative_ptr, sp_pn_len);
            if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
        }
        if (sp_rs_len > 0u && vw.subpanel_row_entry_start_ptr) {
            cr = g_cuda.cuMemcpyHtoD(gp->d_subpanel_row_start, vw.subpanel_row_entry_start_ptr, sp_rs_len * sizeof(uint32_t));
            if (cr != 0) { g_cuda.last_err = cr; t4_gpu_t5_plan_destroy(gp); return T4_ERR_CUDA; }
        }
        total_vram += (uint64_t)(2u * sp_pn_len) + (uint64_t)(sp_rs_len * sizeof(uint32_t));
    }

    gp->vram_bytes = total_vram;
    *out_gp = gp;
    return T4_OK;
}

static uint32_t t5_ceil_log2_u64(uint64_t x) {
    if (x <= 1ULL) return 0u;
    uint32_t b = 0u;
    uint64_t v = x - 1ULL;
    while (v > 0ULL) {
        v >>= 1;
        b += 1u;
    }
    return b;
}

T4_API int32_t t4_gpu_t5_execute_dev(
    const T5GpuPlan *gp,
    uint32_t p_cols,
    uint64_t d_b_mat_i64,
    const uint64_t *d_bank_outputs_i64,
    uint32_t max_b_bits_hint,
    uint64_t stream_handle
) {
    if (!gp || p_cols == 0u || d_b_mat_i64 == 0ULL || !d_bank_outputs_i64) {
        return T4_ERR_BAD_ARGUMENT;
    }
    for (uint32_t bi = 0u; bi < gp->num_banks; bi++) {
        if (gp->banks[bi].num_rows > 0u && d_bank_outputs_i64[bi] == 0ULL) {
            return T4_ERR_BAD_ARGUMENT;
        }
    }

    CUstream stream = (CUstream)(uintptr_t)stream_handle;
    ensure_cuda_mutex_once();
    t4_mutex_lock(&g_cuda.ws_cs);
    int32_t st = ensure_cuda_context_and_ptx(NULL);
    if (st != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return st;
    }
    order_workspace_across_streams_locked(stream);

    uint32_t total_blocks = (gp->num_subpanels != 0u)
        ? (gp->num_subpanels * gp->subpanel_blocks)
        : gp->num_blocks5;
    if (total_blocks == 0u) total_blocks = 1u;
    uint32_t max_stride = (p_cols == 1u) ? 1u
        : ((p_cols <= 4u) ? 4u : ((p_cols <= 8u) ? 8u : ((p_cols <= 16u) ? 16u : 32u)));
    int32_t ws_rc = ensure_t5_workspace_locked(total_blocks, max_stride);
    if (ws_rc != T4_OK) {
        t4_mutex_unlock(&g_cuda.ws_cs);
        return ws_rc;
    }

    uint32_t b_bits = (max_b_bits_hint > 0u && max_b_bits_hint <= 63u) ? max_b_bits_hint : 63u;
    uint32_t sum_bits = gp->max_a_bits + b_bits + t5_ceil_log2_u64((uint64_t)gp->n_inner + 1ULL) + 2u;
    uint32_t use_i128 = (sum_bits > 62u) ? 1u : 0u;

    CUdeviceptr d_b = (CUdeviceptr)d_b_mat_i64;
    CUdeviceptr ws_tbl = g_cuda.ws_t5_table;
    uint32_t n_inner = gp->n_inner;
    uint32_t first_block = 0u;
    CUdeviceptr d_rows = gp->d_rows;
    CUdeviceptr d_planes = gp->d_planes;
    CUdeviceptr d_off16 = gp->d_offsets16;
    CUdeviceptr d_off32 = gp->d_offsets32;
    CUdeviceptr d_off64 = gp->d_offsets64;
    uint32_t off_bytes = gp->offset_bytes;
    CUdeviceptr d_sp_pos = gp->d_subpanel_pos;
    CUdeviceptr d_sp_neg = gp->d_subpanel_neg;
    CUdeviceptr d_sp_rs = gp->d_subpanel_row_start;
    uint32_t tot_rows = gp->total_rows;
    uint32_t tot_planes = gp->num_planes;
    uint32_t sp_blks = gp->subpanel_blocks;
    uint32_t num_sp = gp->num_subpanels;
    int64_t denom = gp->denominator;

    for (uint32_t col0 = 0u; col0 < p_cols; col0 += 32u) {
        uint32_t pw = ((p_cols - col0) < 32u) ? (p_cols - col0) : 32u;
        uint32_t pw_shift = (pw == 1u) ? 0u
            : ((pw <= 4u) ? 2u : ((pw <= 8u) ? 3u : ((pw <= 16u) ? 4u : 5u)));

        uint32_t tbl_threads = total_blocks << pw_shift;
        uint32_t tbl_grid = (tbl_threads + 127u) / 128u;
        if (tbl_grid == 0u) tbl_grid = 1u;
        void *build_args[9] = {
            &d_b, &n_inner, &p_cols, &first_block, &total_blocks,
            &col0, &pw, &pw_shift, &ws_tbl
        };
        CUresult cr = g_cuda.cuLaunchKernel(
            g_cuda.fn_t5_k64_build_table, tbl_grid, 1u, 1u, 128u, 1u, 1u, 0u, stream, build_args, NULL
        );
        if (cr != 0) {
            g_cuda.last_err = cr;
            t4_mutex_unlock(&g_cuda.ws_cs);
            return T4_ERR_CUDA;
        }

        for (uint32_t b_chunk = 0u; b_chunk < gp->num_banks; b_chunk += 3u) {
            uint32_t nb_here = ((gp->num_banks - b_chunk) < 3u) ? (gp->num_banks - b_chunk) : 3u;
            uint32_t row_base = gp->banks[b_chunk].row_start;
            uint32_t m0 = gp->banks[b_chunk].num_rows;
            uint32_t m1 = (nb_here >= 2u) ? gp->banks[b_chunk + 1u].num_rows : 0u;
            uint32_t m2 = (nb_here >= 3u) ? gp->banks[b_chunk + 2u].num_rows : 0u;
            uint32_t b0_end = m0;
            uint32_t b1_end = m0 + m1;
            uint32_t b2_end = m0 + m1 + m2;
            uint32_t row_limit = row_base + b2_end;
            if (b2_end == 0u) continue;

            CUdeviceptr out0 = (CUdeviceptr)d_bank_outputs_i64[b_chunk];
            CUdeviceptr out1 = (nb_here >= 2u) ? (CUdeviceptr)d_bank_outputs_i64[b_chunk + 1u] : 0ULL;
            CUdeviceptr out2 = (nb_here >= 3u) ? (CUdeviceptr)d_bank_outputs_i64[b_chunk + 2u] : 0ULL;

            uint32_t fold_work = b2_end * 32u;
            uint32_t fold_grid = (fold_work + 127u) / 128u;
            if (fold_grid == 0u) fold_grid = 1u;
            void *fold_args[28] = {
                &d_rows, &d_planes,
                &d_off16, &d_off32, &d_off64, &off_bytes,
                &d_sp_pos, &d_sp_neg, &d_sp_rs,
                &tot_rows, &tot_planes, &sp_blks, &num_sp,
                &denom, &use_i128,
                &row_base, &row_limit, &p_cols, &col0, &pw, &pw_shift,
                &ws_tbl,
                &b0_end, &b1_end, &b2_end,
                &out0, &out1, &out2
            };
            cr = g_cuda.cuLaunchKernel(
                g_cuda.fn_t5_k64_fold, fold_grid, 1u, 1u, 128u, 1u, 1u, 0u, stream, fold_args, NULL
            );
            if (cr != 0) {
                g_cuda.last_err = cr;
                t4_mutex_unlock(&g_cuda.ws_cs);
                return T4_ERR_CUDA;
            }
        }
    }

    g_cuda.ws_last_stream = stream;
    g_cuda.ws_has_last_stream = 1;
    g_cuda.ws_event_recorded = 0;
    t4_mutex_unlock(&g_cuda.ws_cs);
    return T4_OK;
}
