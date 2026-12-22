module

/-
Root import module for the formal verification suite accompanying Paper 2:
  *The N^2.25 Barrier Is a Model, Not a Law: Exact O(N^2 log N) Incidence Kernels,
   Zero-Multiplier Engines, and Sub-2-Byte LLM Acceleration*

Modules (158 public theorems total, 0 `sorry`, 0 custom axioms, 100% original MIT code):
  1. `PaperProofs.CartesianGridBoundary` (7 public theorems) — Infinite Cartesian-grid
     polynomial and rational-branch formal identity forcing separating Model 1 generic
     indeterminate circuits from Models 2 and 3.
  2. `PaperProofs.HyperplaneIncidence` (73 public theorems) — Canonical highest-pivot
     projective decomposition of `(ZMod 5)^d \ {0}`, exact universal-ring incidence
     inversion and non-vanishing `[Invertible (5 : R)]` pointwise reconstruction
     (`invertible5_incidence_reconstruction_exact`), row-baseline annihilation, 4-term
     hybrid matrix multiplication and adjoint transpose, projective `4 × 4` nonzero-residue
     line contrast, one-pass Boyer–Moore strict-majority pair cancellation and reference-row
     additive offset recovery, outlier-immune blind recovery for both linearly independent
     (`> 2r` slice-mode margin) and arbitrary (`m < d` 5-point affine-line kernel mode)
     subspaces, end-to-end blind hidden-direction, tap-profile, baseline, and outlier
     operator identification with canonical uniqueness
     (`blind_operator_direction_and_profile_identification_exact`), blind shuffled 2-adic
     valuation extraction, unit-basis coordinate identification, complete signed
     origin-plus-contrast determinant factorization, centered `4 × 4` slice Gram determinant
     (`(N/5)^4 / 5`), and counted multi-layer straight-line `[AddCommGroup R]` (`AddCircuit`)
     and `[CommRing R]` (`RingCircuit`) execution models.
  3. `PaperProofs.Sub225Complexity` (46 public theorems) — Zero-multiply 4-zero sparse
     and all-stage canonical projective-prefix radix-5 butterfly identities & counted
     `AddCircuit` execution (`counted_projectivePrefix_radix5_addCircuit_exact`,
     `((20 d - 25) 5^d + 41) / 4` binary additions/vector), layout-specialized `RingCircuit`
     evaluation-cost bounds for 4-tap and `(k, e)` 4-term hybrid incidence matrix products crossing
     strictly below `N^(9/4)` and `(1/2) N^(9/4)` (`counted_pureFourTap_ringCircuit_crossings_exact`,
     `counted_hybrid_incidence_ringCircuit_sub225_exact`), single-block and block-tiled
     arbitrary-`n` padding, constructive `2 × 2` and `3 × 3` unimodular unit-shear full-rank
     perturbation blocks for every `N >= 2`, counted online generic-base `3(r + s)N^2`
     continued-update `RingCircuit`s crossing setup-inclusive `< (1/2) Q N^(9/4)` up to
     `r̄ + s̄ <= N^(1/4) / 8` (`counted_refreshed_continued_update_ringCircuit_sub225`), and
     degree-3 port-connector Schur/Woodbury exact linear solves.
  4. `PaperProofs.SharedTernaryHorner` (32 public theorems) — Unconditional canonical
     length-`(F + 1)` Non-Adjacent Form (`NAF`) existence, uniqueness, and `<= (F + 2) / 2`
     sparsity (`nafRecode_existsUnique_and_hamming_le`), exact BF16 odd-significand NAF
     bounds, bijective 4-column (`[-40, +40]`) and 5-column (`[-121, +121]`, 243-code)
     ternary indexing, `[AddCommGroup R]`-typed zero-multiplier `T4`/`T5` matrix, unrounded
     affine (`hornerT4Affine_exact`), lossless multi-layer residual-stream
     (`hornerT4ResidualAccum_exact`), and `S`-subpanel `T5` evaluators, tight `(3^b - 1)/2 - b`
     single-gate minimax table optimality across all `b >= 1`
     (`signedTernaryTable_addCircuit_minAdds_exact`), general-`b` sub-cubic `o(N^3)`
     bounded-weight `AddCircuit`s and zero-skipping NAF sparsity dominance over `F`-bit binary
     active-plane sums (`counted_generalBlock_sharedTernaryHorner_subcubic_and_nafSparse_exact`),
     and counted 116-addition/block shared-`T5` `AddCircuit`s strictly dominating unshared
     signed-digit Horner and schoolbook `2 N^3 - N^2` matrix multiplication
     (`counted_hornerT5_addCircuit_dominates_unshared_and_schoolbook`).
-/
public import PaperProofs.CartesianGridBoundary
public import PaperProofs.HyperplaneIncidence
public import PaperProofs.Sub225Complexity
public import PaperProofs.SharedTernaryHorner
