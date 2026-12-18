#ifndef MATRIX_MINIMAL_H
#define MATRIX_MINIMAL_H

/* Companion C11 Library for Exact Algebraic & Multiplier-Free Matrix Products.
 *
 * Implements two compartmentalized matrix engines alongside compiled C11
 * baselines of prior best-known methods under identical compiler settings:
 *
 * Track 1 — Exact Integer Matrix Multiplication (int64_t, 128/256-bit safe):
 *   1. matmul_classical_c11                  : O(N^3) row-k-j baseline
 *   2. matmul_winograd1968_c11               : Winograd (1968) inner-product pairing
 *   3. matmul_strassen1969_c11               : Strassen (1969) 7-product recursion with odd peeling
 *   4. radix5_pruned_incidence_c11           : Projective-pruned F_5^d hyperplane transform (0 muls)
 *      matmul_incidence_ktap_c11             : Sparse k-tap affine-hyperplane product C*(R*B)/q
 *      incidence_panel_prepare_c11           : Retained Z = R*B panel shared across multi-bank readers
 *      matmul_incidence_ktap_with_z_c11      : Zero-recompute multi-bank readout on retained Z
 *      matmul_incidence_padded_c11           : Exact sub-n^2.25 padded product for arbitrary non-5^d n
 *      matmul_incidence_tiled_padded_c11     : Multi-block tiled F_5^d padded product sharing Z_{t,b_j}
 *      solve_incidence_4x4_lines_c11         : Exact O(N log N) rational linear solver via 4x4 lines
 *   5. compile_hybrid_incidence_additive_c11 : Blind 4-term recovery A = u*1^T + 1*v^T + C*R + E
 *      matmul_hybrid_incidence_additive_c11  : 4-term exact matrix product execution
 *      matmul_hybrid_transpose_c11           : Exact O(N^2 log N) adjoint product A^T * G (0 muls in R^T)
 *   6. additive_plan_recover_c11             : Universal O(mk + me) Boyer-Moore reference-row recovery
 *      matmul_additive_plan_c11              : Arbitrary-shape exact additive-residual matrix product
 *   7. apply_inner_frame_shears_c11          : Invariant paired inner-frame shears (A E^-1)(E B) = A B
 *      matmul_continued_update_c11           : Two-sided multi-mode continued product on arbitrary A, B
 *   8. matmul_csd_horner_t5_i64_c11          : Sub-2N^3 0-multiply 5-column ternary Horner integer product
 *   9. port_action_apply_c11                 : Degree-3 universal port-connector operator (int64_t & double)
 *      port_solve_prepare_c11 / port_solve_c11 : Exact O(N) Schur + 2x2 Woodbury linear solver mod 65537
 *  10. shuffled_f5_discover_chart_c11        : Blind 2-adic/GCD shuffled F_5^d chart & gain recovery
 *      shuffled_f5_exact_determinant_c11     : Exact O(N) arbitrary-precision multi-limb signed determinant
 *
 * Track 2 — Exact Arbitrary IEEE-754 BF16 Multi-Bank Matrix Multiplication:
 *   1. bf16_exact_per_cell_c11               : Direct per-cell 576b 2^-266 accumulator + single rounding
 *   2. bf16_exact_per_cell_fast_c11          : Direct per-cell exact product + certified Fast64/128 lane
 *   3. bf16_ucnn_tapson_128bin_c11           : 128-odd-significand bucket + 127-step reverse suffix fold
 *   4. bf16_odd_group_dag_c11                : Resident descending odd-bin stream + shared subset DAG
 *   5. bf16_shared_ternary_horner_t4_c11     : Shared 4-column signed-ternary table + Horner bit-planes
 *   6. seq_bf16_fma_single_round             : True single-rounded fused BF16 FMA baseline
 *      bf16_sequential_float_fma_c11         : Alias to single-rounded sequential BF16 FMA baseline
 *      bf16_sequential_fp32_fma_c11          : Scalar left-to-right FP32-accumulated FMA baseline
 */

#include <stdint.h>

#if defined(_WIN32)
#define MM_API __declspec(dllexport)
#else
#define MM_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MM_BF16_OUT_LIMBS 9 /* 576 magnitude bits > 522 + 32 */

enum mm_status {
    MM_OK = 0,
    MM_BAD_ARGUMENT = 1,
    MM_NONFINITE = 2,
    MM_ALLOCATION_FAILED = 3,
    MM_ERR_OVERFLOW = 4
};

typedef struct mm_build_info {
    const char *compiler_family;
    uint32_t    compiler_version_major;
    uint32_t    compiler_version_minor;
    uint32_t    compiler_version_patch;
    uint64_t    stdc_version;
    uint32_t    has_native_i128;
    uint32_t    has_msvc_intrinsics;
    uint32_t    pointer_bits;
} mm_build_info;

MM_API int mm_get_build_info(mm_build_info *out_info);

/* =========================================================================
 * Track 1: Exact Integer Matrix Multiplication & Hyperplane Decomposition
 * ========================================================================= */

typedef struct mm_int_counters {
    uint64_t multiplications;
    uint64_t additions;
    uint64_t divisions;
    uint64_t total_scalar_ops;
} mm_int_counters;

/* 1. Classical O(M*N*P) cache-friendly i-k-j matrix product: Out[M x P] = A[M x N] * B[N x P] */
MM_API int matmul_classical_c11(
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *a_mat,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* 2. Winograd (1968) commutative inner-product pairing with exact odd-N tail */
MM_API int matmul_winograd1968_c11(
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *a_mat,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* 3. Strassen (1969) recursive 7-product square matrix multiplication (N x N)
 *    with dynamic odd-dimension border peeling and configurable leaf crossover.
 */
MM_API int matmul_strassen1969_c11(
    uint32_t n_order,
    const int64_t *a_mat,
    const int64_t *b_mat,
    int64_t *out_mat,
    uint32_t leaf_size,
    mm_int_counters *counters
);

/* Analytic exact op count helper for Strassen recursion down to arbitrary leaf_size (e.g. 1, 5, 16, 32) */
MM_API int strassen1969_count_ops_c11(
    uint32_t n_order,
    uint32_t leaf_size,
    mm_int_counters *counters
);

/* 4. Pruned F_5^d Affine-Hyperplane Incidence Engine (N = 5^d, d >= 1) */
typedef struct HyperplaneIncidenceSource HyperplaneIncidenceSource;
typedef struct IncidenceKtapPlan IncidenceKtapPlan;
typedef struct IncidencePanel IncidencePanel;
typedef struct IncidenceTiledPlan IncidenceTiledPlan;
typedef struct BlindHybridDecomposition BlindHybridDecomposition;
typedef struct AdditivePlan AdditivePlan;
typedef struct CsdHornerT5Plan CsdHornerT5Plan;

MM_API int hyperplane_incidence_create_c11(
    uint32_t dimension,
    HyperplaneIncidenceSource **out_src
);

MM_API void hyperplane_incidence_destroy_c11(HyperplaneIncidenceSource *src);

/* Single-vector pruned transform z = R * x (0 multiplications) */
MM_API int radix5_pruned_incidence_c11(
    const HyperplaneIncidenceSource *src,
    const int64_t *x_vec,
    int64_t *z_out,
    mm_int_counters *counters
);

/* Row-vectorized panel transform Z[N x P] = R * B[N x P] (0 multiplications) */
MM_API int radix5_pruned_incidence_panel_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *z_mat,
    mm_int_counters *counters
);

/* Canonical projective-prefix radix-5 panel transform Z[N x P] = R * B[N x P] (0 multiplications):
 * Prunes scaled projective aliases at every intermediate stage (d in 1..7), using a certified
 * int32_t SIMD fast lane when max |B| <= INT32_MAX / N, int64_t when max |B| <= INT64_MAX / N,
 * and returning -2 if signed 64-bit headroom is exceeded. */
MM_API int radix5_projective_prefix_panel_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_z_mat,
    mm_int_counters *counters
);

/* Compile sparse k-tap incidence plan either from explicit CSR (row_ptr, col_idx, val, denom)
 * or blindly from raw dense matrix A[M x N] via exact D = q * A * R^{-1}.
 */
MM_API int incidence_ktap_plan_from_csr_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const int64_t *values,
    int64_t denominator,
    IncidenceKtapPlan **out_plan
);

MM_API int incidence_ktap_plan_compile_blind_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    IncidenceKtapPlan **out_plan,
    uint64_t *out_nnz,
    mm_int_counters *compile_counters
);

MM_API void incidence_ktap_plan_destroy_c11(IncidenceKtapPlan *plan);

/* Execute Out[M x P] = C * (R * B) / denominator with 0 multiplications in R * B */
MM_API int matmul_incidence_ktap_c11(
    const IncidenceKtapPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* Prepare retained panel Z = R * B once and share across multiple k-tap left operator banks */
MM_API int incidence_panel_prepare_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t p_cols,
    const int64_t *b_mat,
    IncidencePanel **out_panel,
    mm_int_counters *counters
);

MM_API void incidence_panel_destroy_c11(IncidencePanel *panel);

MM_API int matmul_incidence_ktap_with_z_c11(
    const IncidenceKtapPlan *plan,
    const IncidencePanel *panel,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* Exact padded sub-n^2.25 incidence product for arbitrary inner width n_inner <= K = 5^d (< 5*n_inner) */
MM_API int matmul_incidence_padded_c11(
    const IncidenceKtapPlan *ambient_plan,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* Multi-block tiled F_5^d padded incidence product for arbitrary M x N by N x P matrices:
 * Partitions into K x K tiles (K = 5^d, d in {2..5}), preparing Z_{t, b_j} = R_K * B_{t, b_j} ONCE
 * per inner tile t and sharing across all q_m = ceil(M / K) row-tiles. */
MM_API int incidence_tiled_select_dim_c11(
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    uint32_t k_tap_hint,
    uint32_t *out_dimension,
    uint32_t *out_tile_k
);

MM_API int incidence_tiled_plan_compile_c11(
    uint32_t dimension,
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols_hint,
    uint32_t k_tap_hint,
    const int64_t *a_mat,
    uint32_t a_row_stride,
    IncidenceTiledPlan **out_plan,
    uint64_t *out_total_nnz,
    mm_int_counters *compile_counters
);

MM_API int incidence_tiled_plan_from_csr_c11(
    uint32_t dimension,
    uint32_t m_rows,
    uint32_t n_inner,
    const uint32_t *const *tile_row_ptrs,
    const uint32_t *const *tile_col_idxs,
    const int64_t *const *tile_values,
    const int64_t *tile_denominators,
    IncidenceTiledPlan **out_plan
);

MM_API void incidence_tiled_plan_destroy_c11(IncidenceTiledPlan *plan);

MM_API int matmul_incidence_tiled_padded_c11(
    const IncidenceTiledPlan *tiled_plan,
    uint32_t m_rows,
    uint32_t n_inner,
    uint32_t p_cols,
    const int64_t *a_mat,
    uint32_t a_row_stride,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* Exact O(N log N) rational linear solver A * x = y over Q on F_5^d 5-tap incidence operators
 * via (N - 1) / 4 decoupled 4x4 projective-line solves and one slot-0 backprojection.
 *   row_labels: [N] permutation of 0..N-1 (or NULL for identity 0..N-1)
 *   col_labels: [N] permutation of 0..N-1 (or NULL for identity 0..N-1)
 *   col_gains : [N] nonzero integer column scales v_j (or NULL for unit gains)
 *   row_taps  : [5 * N] per-row integer taps h_{i,0..4} where A_{i,j} = v_j * h_{i, <p_i, q_j> mod 5}
 *   rhs_num   : [N] right-hand-side numerators y_i = rhs_num[i] / rhs_den[i]
 *   rhs_den   : [N] positive right-hand-side denominators (or NULL for integer rhs_den[i] = 1)
 *   out_x_num : [N] reduced rational solution numerators
 *   out_x_den : [N] reduced positive rational solution denominators (gcd(|num|, den) == 1)
 */
MM_API int solve_incidence_4x4_lines_c11(
    const HyperplaneIncidenceSource *src,
    const uint32_t *row_labels,
    const uint32_t *col_labels,
    const int64_t *col_gains,
    const int64_t *row_taps,
    const int64_t *rhs_num,
    const int64_t *rhs_den,
    int64_t *out_x_num,
    int64_t *out_x_den,
    mm_int_counters *counters
);

/* 5. Blind 4-Term Hybrid Decomposition: A = u * 1^T + 1 * v^T + C * R + E */
enum mm_hybrid_candidate_kind {
    MM_HYBRID_CAND_4TERM_FULL     = 0,
    MM_HYBRID_CAND_ROW_INCIDENCE  = 1,
    MM_HYBRID_CAND_PURE_INCIDENCE = 2,
    MM_HYBRID_CAND_PURE_ADDITIVE  = 3
};

typedef struct mm_hybrid_info {
    uint64_t m_rows;
    uint64_t n_cols;
    uint64_t retained_u_nnz;
    uint64_t unique_u_magnitudes;
    uint64_t retained_v_nnz;
    uint64_t retained_incidence_taps;
    uint64_t retained_exceptions;
    uint64_t total_retained_parameters;
    uint64_t selected_candidate;
    uint64_t compile_multiplications;
    uint64_t compile_additions;
    uint64_t compile_numerator_transform_ops;
    uint64_t compile_residual_transform_ops;
    uint64_t compile_mode_and_peel_ops;
    uint64_t compile_full_discovery_ops;
} mm_hybrid_info;

MM_API int compile_hybrid_incidence_additive_c11(
    const HyperplaneIncidenceSource *src,
    uint32_t m_rows,
    const int64_t *a_raw,
    uint32_t max_directions_per_row,
    BlindHybridDecomposition **out_hybrid,
    mm_hybrid_info *out_info
);

MM_API void hybrid_incidence_additive_destroy_c11(BlindHybridDecomposition *hybrid);

MM_API int matmul_hybrid_incidence_additive_c11(
    const BlindHybridDecomposition *hybrid,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* Exact O(N^2 log N) adjoint product Out[N x P] = A^T * G[M x P] (0 multiplications in R^T) */
MM_API int matmul_hybrid_transpose_c11(
    const BlindHybridDecomposition *hybrid,
    uint32_t p_cols,
    const int64_t *g_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* Direct C-ABI hybrid recovery bridge for external callers:
 * Discovers A = u*1^T + 1*v^T + (C*R)/c_denom + E over F_5^d (d in 1..7, cols == 5^d) and invokes
 * build_fn synchronously before freeing temporary C discovery buffers. */
typedef int32_t (*mm_rust_hybrid_builder_fn)(
    const void *rust_src,
    uint32_t m_rows,
    const int64_t *u_vec,
    const int64_t *v_vec,
    const uint32_t *c_row_ptr,
    const uint32_t *c_col_idx,
    const int64_t *c_values,
    int64_t c_denom,
    const uint32_t *e_row_ptr,
    const uint32_t *e_col_idx,
    const int64_t *e_values,
    void **out_rust_plan
);

MM_API int32_t recovery_compile_v1(
    const void *rust_src,
    uint32_t d,
    uint32_t rows,
    uint32_t cols,
    const int64_t *a_mat,
    uint32_t directions,
    mm_rust_hybrid_builder_fn build_fn,
    void **out_rust_plan
);

/* 6. Universal Arbitrary-Dimension O(mk + me) Boyer-Moore Reference-Row Additive Recovery:
 *    A[M x K] = u * 1^T + 1 * v^T + E  (no N = 5^d restriction, full int64_t overflow safety)
 */
typedef struct mm_additive_plan_info {
    uint64_t m_rows;
    uint64_t k_cols;
    uint64_t retained_u_nnz;
    uint64_t unique_u_magnitudes;
    uint64_t retained_v_nnz;
    uint64_t retained_exceptions;
    uint64_t total_retained_parameters;
    uint64_t certified_lower_bound;
    uint64_t reference_row_selected;
    uint64_t reference_rows_tested;
} mm_additive_plan_info;

MM_API int additive_plan_recover_c11(
    uint32_t m_rows,
    uint32_t k_cols,
    const int64_t *a_mat,
    AdditivePlan **out_plan,
    mm_additive_plan_info *out_info
);

MM_API void additive_plan_destroy_c11(AdditivePlan *plan);

MM_API int matmul_additive_plan_c11(
    const AdditivePlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *out_mat,
    mm_int_counters *counters
);

/* 7. Generic Unstructured Matrix Pillars: Paired Inner-Frame Shears & Two-Sided Continued Products */

/* Apply paired elementary inner-coordinate shears (A <- A * E^{-1}, B <- E * B) leaving A * B invariant */
MM_API int apply_inner_frame_shears_c11(
    uint32_t m_rows,
    uint32_t k_inner,
    uint32_t p_cols,
    int64_t *a_mat,
    int64_t *b_mat,
    uint32_t num_shears,
    const uint32_t *shear_i,
    const uint32_t *shear_j,
    const int64_t *shear_t,
    mm_int_counters *counters
);

/* Update C <- (A + U * V^T) * (B + S * T^T) for arbitrary unstructured dense
 * A[M x K], B[K x P], U[M x r], V[K x r], S[K x s], T[P x s].
 *   - When update_ab_in_place == 0 (refresh=0): contracts C + U*(V^T*B) + (A*S + U*(V^T*S))*T^T
 *     using a 384-bit final accumulator in the wide lane.
 *   - When update_ab_in_place != 0 (refresh=1): uses the staged contraction
 *     Z = V^T*B, A' = A + U*V^T, C' = C + U*Z + (A'*S)*T^T, B' = B + S*T^T
 *     (3*(r + s)*N^2 multiplications for M = K = P = N, eliminating the 2*r*s*N cross term)
 *     with atomic rollback if A', B', or C' overflows int64_t.
 */
MM_API int matmul_continued_update_c11(
    uint32_t m_rows,
    uint32_t k_inner,
    uint32_t p_cols,
    uint32_t r_left_modes,
    uint32_t s_right_modes,
    int64_t *a_mat,
    int64_t *b_mat,
    int64_t *c_mat,
    const int64_t *u_mat,
    const int64_t *v_mat,
    const int64_t *s_mat,
    const int64_t *t_mat,
    int update_ab_in_place,
    mm_int_counters *counters
);

/* 8. Sub-2N^3 Multiplier-Free 5-Column Shared Ternary Horner Integer Multi-Bank Contraction (CSD-Horner-T5) */
typedef struct mm_csd_t5_counters {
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
} mm_csd_t5_counters;

MM_API int csd_horner_t5_plan_create_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    int64_t denominator,
    CsdHornerT5Plan **out_plan
);

/* Retained plan allocation requests, including unused capacity, excluding temporary scratch. */
MM_API uint64_t csd_horner_t5_plan_requested_bytes_c11(const CsdHornerT5Plan *plan);

MM_API void csd_horner_t5_plan_destroy_c11(CsdHornerT5Plan *plan);

MM_API int csd_horner_t5_execute_c11(
    const CsdHornerT5Plan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    int lazy_table,
    mm_csd_t5_counters *counters
);

MM_API int matmul_csd_horner_t5_i64_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    mm_csd_t5_counters *counters
);

/* Compact CPU T5 implementation.  The original CsdHornerT5Plan/API above is
 * preserved unchanged as the historical/reference implementation.  This plan
 * groups positive and negative table offsets within each plane, evaluates a
 * contiguous output-column panel, and chooses a certified 32/64/256-bit lane.
 * Large inner dimensions use local uint16 offsets in 64-block K-subpanels;
 * global plane partials preserve the original addition and Horner counts.
 * It performs no general multiplication of supplied matrix values.
 * Input matrices and output matrices must not overlap.
 */
typedef struct CsdHornerT5CpuPlan CsdHornerT5CpuPlan;

typedef struct mm_csd_t5_cpu_plan_info {
    uint32_t num_banks;
    uint32_t total_rows;
    uint32_t n_inner;
    uint32_t num_blocks5;
    uint32_t num_planes;
    uint32_t max_a_bits;
    uint32_t offset_bytes;
    uint32_t reserved;
    uint64_t stored_block_codes;
    uint64_t naf_nonzero_trits;
    uint64_t requested_plan_bytes;
    uint64_t compiler_scratch_bytes;
} mm_csd_t5_cpu_plan_info;

typedef struct mm_csd_t5_cpu_exec_info {
    uint32_t accumulator_bits;
    uint32_t table_element_bits;
    uint32_t panel_columns;
    uint32_t offset_bytes;
    uint64_t table_workspace_bytes;
    uint64_t peak_execution_workspace_bytes;
    uint64_t table_additions_per_column;
    uint64_t reserved;
} mm_csd_t5_cpu_exec_info;

MM_API int csd_horner_t5_cpu_plan_create_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t n_inner,
    const int64_t *const *bank_a_mats,
    int64_t denominator,
    CsdHornerT5CpuPlan **out_plan
);

MM_API void csd_horner_t5_cpu_plan_destroy_c11(CsdHornerT5CpuPlan *plan);

MM_API int csd_horner_t5_cpu_plan_info_c11(
    const CsdHornerT5CpuPlan *plan,
    mm_csd_t5_cpu_plan_info *info
);

/* panel_columns == 0 selects a portable default, otherwise 1..32 are valid.
 * Powers of two specify a maximum panel width; smaller constant-width panels
 * handle the final columns without evaluating or counting padded outputs.
 * The call includes response-table construction and temporary allocation.
 * Optional counters describe this grouped eager schedule, including any
 * reduction in first-term negations, rather than a reference schedule.
 * Memory information counts requested table/partial allocation, alignment
 * reserve and an explicit accumulator bound, excluding allocator headers and
 * compiler spills.  compiler_scratch_bytes includes temporary packing cursors
 * and the old offsets during the optional compact-plan conversion.
 */
MM_API int csd_horner_t5_cpu_execute_c11(
    const CsdHornerT5CpuPlan *plan,
    uint32_t p_cols,
    const int64_t *b_mat,
    int64_t *const *bank_out_mats,
    uint32_t panel_columns,
    mm_csd_t5_counters *counters,
    mm_csd_t5_cpu_exec_info *info
);

/* 9. Universal Degree-3 Port-Connector Operator (N = 2*n^2 - n) & Exact Schur-Woodbury PortSolve */
typedef struct PortActionPlan PortActionPlan;
typedef struct PortSolvePlan PortSolvePlan;

typedef struct mm_port_action_info {
    uint64_t input_order_n;
    uint64_t matrix_order;
    uint64_t directed_edges;
    uint64_t dense_f64_bytes;
    uint64_t c11_one_dir_bytes;
    uint64_t c11_two_dir_bytes;
    uint64_t padded64_one_dir_bytes;
    uint64_t padded64_two_dir_bytes;
    uint64_t csr_u32_one_dir_bytes;
    uint64_t csr_64_one_dir_bytes;
} mm_port_action_info;

MM_API int port_action_prepare_c11(
    uint32_t input_order_n,
    uint32_t matrix_order,
    uint32_t num_edges,
    const uint32_t *edge_rows,
    const uint32_t *edge_cols,
    const int64_t *edge_gains,
    const int64_t *row_u,
    const int64_t *col_v,
    PortActionPlan **out_plan,
    mm_port_action_info *out_info
);

MM_API void port_action_destroy_c11(PortActionPlan *plan);

/* Apply prepared degree-3 port operator (or its transpose when transpose != 0)
 * to an [N x rhs_cols] right-hand side (`rhs_cols >= 1`) in either IEEE-754 double (`use_double != 0`)
 * or exact overflow-checked int64_t (`use_double == 0`).
 */
MM_API int port_action_apply_c11(
    const PortActionPlan *plan,
    int transpose,
    int use_double,
    uint32_t rhs_cols,
    const void *x_in,
    void *y_out,
    mm_int_counters *counters
);

/* Prepare exact O(N) Schur-complement + 2x2 Woodbury linear solver over F_65537 for
 * A'[row_perm[i], col_perm[j]] = (E + u_int * 1^T + 1 * v_int^T)[i, j] mod 65537
 * of order N = 2*n^2 - n (`n_grid >= 1`). Passing NULL for internal connector weights
 * uses unit weights; passing NULL for row_perm / col_perm uses identity order.
 */
MM_API int port_solve_prepare_c11(
    uint32_t n_grid,
    const int64_t *external_w,
    const int64_t *row_left,
    const int64_t *row_right,
    const int64_t *col_left,
    const int64_t *col_right,
    const int64_t *u_int,
    const int64_t *v_int,
    const uint32_t *row_perm,
    const uint32_t *col_perm,
    PortSolvePlan **out_plan,
    mm_int_counters *prep_counters
);

MM_API void port_solve_destroy_c11(PortSolvePlan *plan);

/* Solve A' * x == external_rhs (mod 65537) in O(N) field operations with zero heap allocations
 * (uses plan-owned scratch buffers; concurrent multi-thread callers should use one PortSolvePlan per thread). */
MM_API int port_solve_c11(
    const PortSolvePlan *plan,
    const int64_t *external_rhs,
    int64_t *out_external_x,
    mm_int_counters *counters
);

/* Evaluate out_external_y = A' * external_x (mod 65537) in O(N) field operations */
MM_API int port_solve_apply_mod_c11(
    const PortSolvePlan *plan,
    const int64_t *external_x,
    int64_t *out_external_y,
    mm_int_counters *counters
);

/* General CSR + rank-2 (E_csr + u * 1^T + 1 * v^T) matvec/panel comparator (double or exact int64_t) */
MM_API int csr_plus_rank2_apply_c11(
    uint32_t matrix_order,
    const uint32_t *row_ptr,
    const uint32_t *col_idx,
    const void *values,
    const void *row_u,
    const void *col_v,
    int use_double,
    uint32_t rhs_cols,
    const void *x_in,
    void *y_out,
    mm_int_counters *counters
);

/* Dense O(N^3) Gaussian elimination linear solver A * x == rhs (mod 65537) comparator */
MM_API int dense_solve_f65537_c11(
    uint32_t matrix_order,
    const int64_t *a_dense,
    const int64_t *rhs,
    int64_t *out_x,
    mm_int_counters *counters
);

/* 10. Hidden-Shuffled F_5^d Blind 2-Adic/GCD Chart Discovery & O(N) Exact Multi-Limb Determinant */

/* Blindly discover shuffled row/column F_5^d coordinates, odd column gains v_j, and per-row
 * 5-tap weights h_{i,0..4} from raw signed 64-bit matrix entries A_{i,j} = v_j * h_{i, <p_i, q_j> mod 5}
 * (N = 5^d, d >= 1, ctz(|A_{i,j}|) == <p_i, q_j> mod 5), certifying 100% entry reconstruction.
 */
MM_API int shuffled_f5_discover_chart_c11(
    uint32_t n_order,
    const int64_t *a_mat,
    uint32_t *out_dimension,
    uint32_t *out_row_labels,
    uint32_t *out_col_labels,
    int64_t *out_col_gains,
    int64_t *out_row_taps,
    mm_int_counters *counters
);

/* Compute the exact signed arbitrary-precision integer determinant det(A) in O(N) operations
 * from a discovered (or explicit) F_5^d local-reader chart via (N - 1) / 4 projective-line
 * 4x4 minors, permutation signs, 5^((d + (4d - 5)|L_d|)/2) Gram factor, and mod-31 Kronecker
 * orientation, writing little-endian base-2^64 magnitude limbs.
 */
MM_API int shuffled_f5_exact_determinant_c11(
    uint32_t dimension,
    const uint32_t *row_labels,
    const uint32_t *col_labels,
    const int64_t *col_gains,
    const int64_t *row_taps,
    int32_t *out_sign,
    uint32_t *out_bit_length,
    uint64_t *out_limbs_le,
    uint32_t max_limbs,
    uint32_t *out_num_limbs,
    mm_int_counters *counters
);

/* Dense O(N^3) deferred-reduction modular Gaussian elimination determinant mod 29-bit primes */
MM_API int dense_det_mod_primes_c11(
    uint32_t n_order,
    const int64_t *a_dense,
    uint32_t num_primes,
    const uint32_t *primes,
    uint32_t *out_residues,
    mm_int_counters *counters
);

/* Dense O(N^3 * bits) Hadamard-certified multi-prime Garner-CRT exact integer determinant comparator */
MM_API int dense_det_crt_c11(
    uint32_t n_order,
    const int64_t *a_dense,
    uint32_t target_bits,
    int32_t *out_sign,
    uint32_t *out_bit_length,
    uint64_t *out_limbs_le,
    uint32_t max_limbs,
    uint32_t *out_num_limbs,
    uint32_t *out_primes_used,
    mm_int_counters *counters
);

/* =========================================================================
 * Track 2: Exact Arbitrary IEEE-754 BF16 Multi-Bank Matrix Multiplication
 * ========================================================================= */

enum mm_bf16_method {
    MM_BF16_EXACT_PER_CELL           = 0, /* Direct per-cell 576b 2^-266 accumulator + single rounding */
    MM_BF16_UCNN_TAPSON_128BIN       = 1, /* 128-odd-bin bucket array + 127-step reverse suffix fold */
    MM_BF16_ODD_GROUP_DAG            = 2, /* Resident descending odd-bin stream + shared subset DAG */
    MM_BF16_SHARED_TERNARY_HORNER_T4 = 3, /* Shared 4-col ternary table + Horner bit-plane gap fold */
    MM_BF16_EXACT_PER_CELL_FAST      = 4  /* Direct per-cell exact product + certified Fast64/128 lane */
};

typedef struct mm_bf16_plan mm_bf16_plan;
typedef struct mm_bf16_source mm_bf16_source;

typedef struct mm_bf16_plan_info {
    uint64_t method;
    uint64_t num_banks;
    uint64_t total_rows;
    uint64_t columns;
    uint64_t raw_weight_bytes;
    uint64_t packed_plan_bytes;
    uint64_t allocated_struct_footprint_bytes;
    uint64_t shared_table_or_dag_nodes;
    uint64_t reused_term_merges;
    uint64_t total_nonzero_weights;
    uint64_t total_occupied_bins_or_planes;
    uint64_t multi_member_groups;
    uint64_t singleton_terms;
    uint64_t rtl_gap_shift_cycles;
    uint64_t rtl_exact_tile_clocks_per_drive;
} mm_bf16_plan_info;

typedef struct mm_bf16_counters {
    uint64_t input_words_decoded;
    uint64_t input_nonzero_words;
    uint64_t shared_precompute_additions;
    uint64_t group_or_plane_additions;
    uint64_t table_or_dag_reads;
    uint64_t singleton_reads;
    uint64_t alignment_shifts;
    uint64_t bin_or_horner_accumulations;
    uint64_t suffix_or_fold_additions;
    uint64_t gap_shifts;
    uint64_t final_scale_shifts;
    uint64_t general_data_multiplications;
    uint64_t rows_fast64;
    uint64_t rows_fast128;
    uint64_t rows_full576;
    uint64_t peak_live_accumulator_bytes;
    uint64_t architectural_worst_case_state_bytes;
    uint64_t shared_table_allocated_bytes;
} mm_bf16_counters;

/* Plan lifecycle for exact BF16 methods (0..4) */
MM_API int mm_bf16_plan_create_c11(
    uint32_t method,
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    mm_bf16_plan **out_plan
);

MM_API void mm_bf16_plan_destroy_c11(mm_bf16_plan *plan);
MM_API int  mm_bf16_plan_get_info_c11(const mm_bf16_plan *plan, mm_bf16_plan_info *out_info);

MM_API int mm_bf16_source_prepare_c11(
    const mm_bf16_plan *plan,
    const uint16_t *input_words,
    mm_bf16_source **out_source,
    mm_bf16_counters *counters
);

MM_API void mm_bf16_source_destroy_c11(mm_bf16_source *source);

MM_API int mm_bf16_execute_bank_c11(
    const mm_bf16_plan *plan,
    uint32_t bank_index,
    const mm_bf16_source *source,
    uint64_t *out_magnitudes,
    int32_t *out_signs,
    uint16_t *out_bf16,
    mm_bf16_counters *counters
);

/* Explicit single-call entrypoints for all 5 Track-2 BF16 methods across B banks x D drives:
 *   drives_row_major: `num_drives * columns` BF16 words
 *   bank_outputs:     array of `num_banks` pointers, each `num_drives * bank_rows[b]` BF16 words
 */
MM_API int bf16_exact_per_cell_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

MM_API int bf16_exact_per_cell_fast_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

MM_API int bf16_ucnn_tapson_128bin_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

MM_API int bf16_odd_group_dag_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

MM_API int bf16_shared_ternary_horner_t4_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

/* Optional mixed-drive scheduling. The output layout and plan types are the same
 * as the corresponding existing entrypoints. With counters == NULL, eligible
 * drives retain panel reuse while zero and wide drives are handled separately.
 * With non-NULL counters, the unchanged reference execution is selected; those
 * counters describe that reference schedule, not the partitioned execution.
 */
MM_API int bf16_shared_ternary_horner_t4_partitioned_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

MM_API int bf16_exact_per_cell_fast_partitioned_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

/* Explicit 1-drive-at-a-time (unbatched) zero-churn execution for any BF16 plan (methods 0..4) */
MM_API int mm_bf16_execute_unbatched_c11(
    const mm_bf16_plan *plan,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

/* 5a. True single-rounded left-to-right fused BF16 FMA baseline (zero double-rounding) */
MM_API int seq_bf16_fma_single_round(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

MM_API int bf16_sequential_float_fma_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

/* 5b. Conventional left-to-right FP32-accumulated FMA baseline (rounded to BF16 at row end) */
MM_API int bf16_sequential_fp32_fma_c11(
    uint32_t num_banks,
    const uint32_t *bank_rows,
    uint32_t columns,
    const uint16_t *const *bank_weights,
    uint32_t num_drives,
    const uint16_t *drives_row_major,
    uint16_t *const *bank_outputs,
    mm_bf16_counters *counters
);

#ifdef __cplusplus
}
#endif

#endif /* MATRIX_MINIMAL_H */
