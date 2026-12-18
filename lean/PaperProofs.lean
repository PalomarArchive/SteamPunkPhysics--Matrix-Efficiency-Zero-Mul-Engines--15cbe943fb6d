module

/-
Root import module for the formal verification suite accompanying Paper 2:
  *Breaking N^2.25 Beyond Indeterminate Circuits: Exact O(N^2 log N) Incidence Kernels,
   Amortized Generic-Base Updates, and Zero-Multiplier BF16 / Integer Engines*

Modules (113 public theorems total, 0 `sorry`, 0 custom axioms, 100% original MIT code):
  1. `PaperProofs.CartesianGridBoundary` (7 public theorems) — Infinite Cartesian-grid
     polynomial and rational-branch formal identity forcing separating Model 1 generic
     indeterminate circuits from Models 2 and 3.
  2. `PaperProofs.HyperplaneIncidence` (41 public theorems) — Canonical highest-pivot
     projective decomposition of `(ZMod 5)^d \ {0}`, exact universal-ring incidence
     inversion, row-baseline annihilation, 4-term hybrid matrix multiplication and adjoint
     transpose, projective `4 × 4` nonzero-residue line contrast, one-pass Boyer–Moore
     strict-majority pair cancellation and reference-row additive offset recovery,
     outlier-immune blind recovery for both linearly independent (`> 2r` slice-mode margin)
     and linearly dependent/congested (`m < d` 5-point affine-line kernel mode) subspaces,
     and blind shuffled 2-adic valuation extraction, unit-basis coordinate identification,
     complete signed origin-plus-contrast determinant factorization, and centered `4 × 4`
     slice Gram determinant (`(N/5)^4 / 5`).
  3. `PaperProofs.Sub225Complexity` (37 public theorems) — Zero-multiply 4-zero sparse
     radix-5 butterfly permutation identities, exact closed-form pruned addition counts
     (`20(d - 2)5^d + 104` for `d >= 2`), concrete finite-order plus universal all-`d`
     crossings strictly below `N^(9/4)` and `(1/2) N^(9/4)`, all-`n` `< 5 n` radix-5
     zero-padding (`Nat.clog 5 n`), `< 25 k n^2` `k`-tap envelopes, and fixed-tile-`K`
     block-tiled matrix product extraction under arbitrary padded-column completions of `A`,
     constructive `2 × 2` and `3 × 3` unimodular unit-shear full-rank perturbation blocks
     (`det E = 1`, `|det(E - I)| = 1`) for every `N >= 2`, arbitrary-dense-base and
     refreshed-factor (`3(r + s)N^2`) two-sided continued products with concrete small-`N`
     (`N >= 258`, `N >= 1298`, `N >= 4098`), per-step fixed-rank, and universal all-integer-
     `N >= 1` quarter-power (`r̄ + s̄ <= N^(1/4) / 8`, `Q >= 9 N^(3/4)`) setup-inclusive
     amortized sub-`(1/2) N^(9/4)` dominance, and universal degree-3 port-connector sparse
     edge envelopes, bidiagonal connector recurrence, and rank-`r` Woodbury port-background
     linear solves.
  4. `PaperProofs.SharedTernaryHorner` (28 public theorems) — Lossless canonical length-
     `(F + 1)` Non-Adjacent Form (`NAF`) recoding and uniqueness (`nafRecode_unique`),
     exact BF16 odd-significand NAF sparsity (`<= 5` nonzeros, total `441` across all `128`
     odd 8-bit significands), bijective 4-column (`[-40, +40]`) and 5-column (`[-121, +121]`,
     243-code) signed balanced-ternary indexing, `[AddCommGroup R]`-typed zero-multiplier
     shared-table `CSD-Horner-T4`, unrounded affine (`hornerT4Affine_exact`), lossless multi-
     layer residual-stream accumulation (`hornerT4ResidualAccum_exact`), and full plus `K`-
     subpanel partitioned `CSD-Horner-T5` (`hornerT5Subpanel_exact`) evaluators proved equal
     to the exact ring matrix and affine residual expressions over `[CommRing R]`.
-/
public import PaperProofs.CartesianGridBoundary
public import PaperProofs.HyperplaneIncidence
public import PaperProofs.Sub225Complexity
public import PaperProofs.SharedTernaryHorner
