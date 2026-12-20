module

/-
Formal verification of the Sub-`N^(9/4) = N^2.25` Algebraic Complexity Crossing Theorems
for the four-term hybrid affine-hyperplane incidence matrix multiplication family over `(ZMod 5)^d`.
-/
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import PaperProofs.HyperplaneIncidence
public import Mathlib.Tactic

@[expose] public section

namespace PaperProofs.Sub225Complexity

open scoped BigOperators

/-! ## Part 1: Matrix Orders and Exact Scalar Operation Count Models -/

/-- Matrix order `N = 5^d` associated with dimension `d`. -/
def orderN (d : ℕ) : ℕ := 5 ^ d

/-- Exact scalar data multiplications for a pure `k`-tap hyperplane-incidence product `C * (R * B)`. -/
def pureIncidenceMuls (d k : ℕ) : ℕ :=
  k * (orderN d) ^ 2

/-- Exact upper bound on scalar multiplications for multiplying two `N × N` matrices (`N = 5^d`)
via the four-term hybrid decomposition `A = u 1^T + 1 v^T + C R + E` with at most `k` active
hyperplane-incidence taps per row and at most `e` sparse residual entries per row
(`2 N^2` baseline multiplications + `k N^2` tap multiplications + `e N^2` residual multiplications). -/
def hybridMuls (d k e : ℕ) : ℕ :=
  (2 + k + e) * (orderN d) ^ 2

/-- Closed-form exact addition count for applying the projective-pruned, structural-zero-aware
radix-5 hyperplane incidence transform `z = R x` to one length-`5^d` column vector (`0` multiplications). -/
def prunedRadixAddsPerVec : ℕ → ℕ
  | 0 => 0
  | 1 => 4
  | m + 2 => 20 * m * 5 ^ (m + 2) + 104

/-- Explicit stage-by-stage addition count of the pruned radix-5 hyperplane transform:
summing intermediate butterfly stages `s = 0 .. d - 2` (where offset `0` retains four structural
zeros costing `4` additions and non-zero offsets cost `5 × 20 = 100` additions) plus the final
stage `s = d - 1` (pruned to canonical projective directions with highest nonzero digit `1`
and nonzero phase residues `t ∈ {1, 2, 3, 4}`). -/
def prunedRadixStageAdds (d : ℕ) : ℕ :=
  if d = 0 then 0
  else if d = 1 then 4
  else
    (∑ s ∈ Finset.range (d - 1),
      (4 * 5 ^ (d - 1 - s) + 100 * 5 ^ (d - 1 - s) * (5 ^ s - 1))) +
    (4 + 20 * (5 ^ (d - 1) - 1))

/-- Equivalence of the stage-by-stage radix-5 butterfly count and the closed form
`20 * (d - 2) * 5^d + 104` for all `d ≥ 2`. -/
theorem prunedRadixStageAdds_eq_closed_form (d : ℕ) :
    prunedRadixStageAdds d = prunedRadixAddsPerVec d := by
  rcases d with _ | _ | m
  · rfl
  · rfl
  · induction m with
    | zero => decide
    | succ m ih =>
      have hih :
          (∑ s ∈ Finset.range (m + 1),
            (4 * 5 ^ (m + 1 - s) + 100 * 5 ^ (m + 1 - s) * (5 ^ s - 1))) +
          (4 + 20 * (5 ^ (m + 1) - 1)) = 20 * m * 5 ^ (m + 2) + 104 := by
        simpa [prunedRadixStageAdds, prunedRadixAddsPerVec] using ih
      change (∑ s ∈ Finset.range (m + 2),
          (4 * 5 ^ (m + 2 - s) + 100 * 5 ^ (m + 2 - s) * (5 ^ s - 1))) +
        (4 + 20 * (5 ^ (m + 2) - 1)) = 20 * (m + 1) * 5 ^ (m + 3) + 104
      rw [Finset.sum_range_succ]
      have hscale :
          (∑ s ∈ Finset.range (m + 1),
            (4 * 5 ^ (m + 2 - s) + 100 * 5 ^ (m + 2 - s) * (5 ^ s - 1))) =
          5 * (∑ s ∈ Finset.range (m + 1),
            (4 * 5 ^ (m + 1 - s) + 100 * 5 ^ (m + 1 - s) * (5 ^ s - 1))) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro s hs
        have hslt : s < m + 1 := Finset.mem_range.mp hs
        have hsub : m + 2 - s = (m + 1 - s) + 1 := by omega
        rw [hsub, pow_succ']
        ring
      rw [hscale]
      have hsub_last : m + 2 - (m + 1) = 1 := by omega
      rw [hsub_last]
      have hp_pos : 1 ≤ 5 ^ (m + 1) := Nat.one_le_pow (m + 1) 5 (by decide)
      have hp2 : 5 ^ (m + 2) = 5 * 5 ^ (m + 1) := by rw [pow_succ']
      have hp3 : 5 ^ (m + 3) = 25 * 5 ^ (m + 1) := by
        calc 5 ^ (m + 3) = 5 * 5 ^ (m + 2) := by rw [pow_succ']
        _ = 25 * 5 ^ (m + 1) := by rw [hp2]; ring
      have hlhs_ih :
          20 * m * 5 ^ (m + 2) = 100 * m * 5 ^ (m + 1) := by
        rw [hp2]; ring
      have hrhs_ih :
          20 * (m + 1) * 5 ^ (m + 3) = 5 * (100 * m * 5 ^ (m + 1)) + 500 * 5 ^ (m + 1) := by
        rw [hp3]; ring
      rw [hlhs_ih] at hih
      rw [hrhs_ih, hp2]
      omega

/-- Exact concrete addition counts of the pruned radix-5 transform at `d = 1, 2, 3, 4`. -/
theorem prunedRadixAdds_concrete_values :
    prunedRadixAddsPerVec 1 = 4 ∧
    prunedRadixAddsPerVec 2 = 104 ∧
    prunedRadixAddsPerVec 3 = 2604 ∧
    prunedRadixAddsPerVec 4 = 25104 := by
  decide

/-- For every dimension `d`, the pruned radix-5 transform uses at most `20 * d * 5^d` additions. -/
theorem prunedRadixAddsPerVec_le_unpruned (d : ℕ) :
    prunedRadixAddsPerVec d ≤ 20 * d * orderN d := by
  rcases d with _ | _ | m
  · simp [prunedRadixAddsPerVec, orderN]
  · decide
  · change 20 * m * 5 ^ (m + 2) + 104 ≤ 20 * (m + 2) * 5 ^ (m + 2)
    have hpow : 25 ≤ 5 ^ (m + 2) := by
      calc 25 = 5 ^ 2 := by norm_num
      _ ≤ 5 ^ (m + 2) := Nat.pow_le_pow_right (by decide) (by omega)
    have hsplit : 20 * (m + 2) * 5 ^ (m + 2) = 20 * m * 5 ^ (m + 2) + 40 * 5 ^ (m + 2) := by
      ring
    omega

/-- Total scalar operation envelope (multiplications + additions) using the unpruned
`20 * d * N^2` radix-5 transform bound plus `(5 + 2*k + 2*e) * N^2` contraction operations. -/
def hybridTotalOps (d k e : ℕ) : ℕ :=
  20 * d * (orderN d) ^ 2 + (5 + 2 * k + 2 * e) * (orderN d) ^ 2

/-- Tighter total scalar operation count using `prunedRadixAddsPerVec d * orderN d`. -/
def hybridPrunedTotalOps (d k e : ℕ) : ℕ :=
  prunedRadixAddsPerVec d * orderN d + (5 + 2 * k + 2 * e) * (orderN d) ^ 2

theorem hybridPrunedTotalOps_le_hybridTotalOps (d k e : ℕ) :
    hybridPrunedTotalOps d k e ≤ hybridTotalOps d k e := by
  unfold hybridPrunedTotalOps hybridTotalOps
  have h1 := Nat.mul_le_mul_right (orderN d) (prunedRadixAddsPerVec_le_unpruned d)
  have h2 : 20 * d * orderN d * orderN d = 20 * d * (orderN d) ^ 2 := by ring
  omega

/-! ## Part 1B: Algebraic Radix-5 Butterfly Sparsity and Zero-Addition Unit Branch Pruning -/

/-- A 4-zero sparse 5-slot tuple `(x, 0, 0, 0, 0)` indexed by `s : ZMod 5`. -/
def sparseSlot5 {R : Type*} [Zero R] (x : R) (s : ZMod 5) : R :=
  if s = 0 then x else 0

/-- Single radix-5 butterfly step combining five 5-slot child accumulators
`child : ZMod 5 → (ZMod 5 → R)` along top-coordinate branch `a : ZMod 5`,
typed strictly over `[AddCommGroup R]` (`0` multiplications in `R`). -/
def radix5Butterfly {R : Type*} [AddCommGroup R]
    (child : ZMod 5 → ZMod 5 → R) (a : ZMod 5) (t : ZMod 5) : R :=
  ∑ r : ZMod 5, child r (t - a * r)

/-- **Sparse Radix-5 Butterfly Branch `a = 0` (`sparse_radix5_butterfly_branch_zero`):**
When all five input 5-slot tuples have the 4-zero sparse form `(v r, 0, 0, 0, 0)`,
branch `a = 0` outputs `(∑ r, v r, 0, 0, 0, 0)` (`sparseSlot5 (∑ r, v r)`),
preserving 4-zero sparsity across stages while costing only `4` additions. -/
theorem sparse_radix5_butterfly_branch_zero {R : Type*} [AddCommGroup R]
    (v : ZMod 5 → R) :
    radix5Butterfly (fun r => sparseSlot5 (v r)) 0 =
      sparseSlot5 (∑ r : ZMod 5, v r) := by
  funext t
  unfold radix5Butterfly sparseSlot5
  simp only [zero_mul, sub_zero]
  by_cases ht : t = 0
  · simp [ht]
  · simp [ht]

/-- **Sparse Radix-5 Butterfly Nonzero Unit Branch (`sparse_radix5_butterfly_branch_unit`):**
When all five input 5-slot tuples have the 4-zero sparse form `(v r, 0, 0, 0, 0)`,
every nonzero branch `a : (ZMod 5)ˣ` outputs the pure slot permutation
`fun t => v (((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * t)` requiring **0 additions** in `R`. -/
theorem sparse_radix5_butterfly_branch_unit {R : Type*} [AddCommGroup R]
    (v : ZMod 5 → R) (a : (ZMod 5)ˣ) :
    radix5Butterfly (fun r => sparseSlot5 (v r)) (a : ZMod 5) =
      fun t => v (((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * t) := by
  funext t
  dsimp only [radix5Butterfly, sparseSlot5]
  rw [Finset.sum_eq_single (((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * t)]
  · have hhit : t - (a : ZMod 5) * (((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * t) = 0 := by
      rw [← mul_assoc, Units.mul_inv, one_mul, sub_self]
    rw [if_pos hhit]
  · intro r _ hr
    have hmiss : t - (a : ZMod 5) * r ≠ 0 := by
      intro h0
      apply hr
      have h1 : (a : ZMod 5) * r = t := (sub_eq_zero.mp h0).symm
      calc r = 1 * r := (one_mul r).symm
        _ = (((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (a : ZMod 5)) * r := by rw [Units.inv_mul]
        _ = ((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * ((a : ZMod 5) * r) := mul_assoc _ _ _
        _ = ((a⁻¹ : (ZMod 5)ˣ) : ZMod 5) * t := by rw [h1]
    rw [if_neg hmiss]
  · intro hnot
    exact False.elim (hnot (Finset.mem_univ _))

/-! ## Part 2: Concrete Finite-Order `N^(9/4) = N^2.25` Crossing Theorems -/

/-- **Finite-Order `N^2.25` Crossing at `d = 3` (`N = 125`):**
With row and column baselines plus `1` hyperplane tap/row (`hybridMuls 3 1 0 = 3 * 125^2 = 46,875`,
or equivalently `3` pure incidence taps/row), exact multiplications are strictly below
`125^(9/4) ≈ 52,245.3`, certified in exact integers by `(3 * 125^2)^4 < 125^9`. -/
theorem sub225_muls_d3_1tap :
    (hybridMuls 3 1 0) ^ 4 < (orderN 3) ^ 9 ∧
    (3 * 125 ^ 2) ^ 4 < 125 ^ 9 := by
  decide

/-- **Finite-Order `N^2.25` Crossing at `d = 4` (`N = 625`):**
At `N = 625`, `4 * 625^2 = 1,562,500 < 625^(9/4) = 5^9 = 1,953,125` (covering `4` pure hyperplane
taps/row or `hybridMuls 4 1 1` with baselines + `1` tap/row + `1` residual/row). -/
theorem sub225_muls_d4_4tap :
    (pureIncidenceMuls 4 4) ^ 4 < (orderN 4) ^ 9 ∧
    (hybridMuls 4 1 1) ^ 4 < (orderN 4) ^ 9 ∧
    (4 * 625 ^ 2) ^ 4 < 625 ^ 9 := by
  decide

/-- **Finite-Order Crossing Below Half-Gate Bound `N^(9/4) / 2` at `d = 5` (`N = 3,125`) for 1-Tap Hybrid:**
At `N = 3,125`, `hybridMuls 5 1 0 = 3 * 3125^2` satisfies `2 * Muls < N^(9/4)`. -/
theorem sub225_half_gate_bound_d5_1tap :
    (2 * hybridMuls 5 1 0) ^ 4 < (orderN 5) ^ 9 := by
  decide

/-- **Finite-Order Crossing Below Half-Gate Bound `N^(9/4) / 2` at `d = 6` (`N = 15,625`) for 4 Taps:**
At `N = 15,625`, `4 * (orderN 6)^2` (covering `pureIncidenceMuls 6 4` and `hybridMuls 6 1 1`)
crosses strictly below `N^(9/4) / 2`, certified in exact integers by
`(2 * (4 * (orderN 6)^2))^4 < (orderN 6)^9`. -/
theorem sub225_half_gate_bound_d6_4tap :
    (2 * (4 * (orderN 6) ^ 2)) ^ 4 < (orderN 6) ^ 9 ∧
    (2 * hybridMuls 6 1 1) ^ 4 < (orderN 6) ^ 9 := by
  decide

/-- **Finite-Order Total Scalar Operations Crossing `N^2.25` (`d = 14` pruned, `d = 15` unpruned):**
For `k = 1` tap/row and `e = 1` exception/row, ALL scalar operations (additions + multiplications)
cross strictly below `N^(9/4)` at `d = 14` for the pruned transform (`249^4 < 5^14`) and at `d = 15`
for the unpruned transform envelope (`309^4 < 5^15`). -/
theorem sub225_total_ops_d14_pruned_and_d15_unpruned :
    (hybridPrunedTotalOps 14 1 1) ^ 4 < (orderN 14) ^ 9 ∧
    (hybridTotalOps 15 1 1) ^ 4 < (orderN 15) ^ 9 := by
  norm_num [hybridPrunedTotalOps, hybridTotalOps, prunedRadixAddsPerVec, orderN]

/-! ## Part 3: Universal All-Size Asymptotic Dominance Below `N^2.25` and `N^2.25 / 2` -/

private theorem nat_lt_two_pow (n : ℕ) : n < 2 ^ n := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [pow_succ']
    have h1 : 1 ≤ 2 ^ n := Nat.one_le_pow n 2 (by decide)
    omega

private theorem succ_pow_four_le_two_pow_add20 (m : ℕ) :
    (m + 21) ^ 4 ≤ 2 ^ (m + 20) := by
  induction m with
  | zero => decide
  | succ m ih =>
    have hstep : (m + 22) ^ 4 ≤ 2 * (m + 21) ^ 4 := by
      have hid : (m + 22) ^ 4 +
          (m ^ 4 + 80 * m ^ 3 + 2388 * m ^ 2 + 31496 * m + 154706) =
          2 * (m + 21) ^ 4 := by ring
      omega
    calc (m + 1 + 21) ^ 4 = (m + 22) ^ 4 := by ring
      _ ≤ 2 * (m + 21) ^ 4 := hstep
      _ ≤ 2 * 2 ^ (m + 20) := Nat.mul_le_mul_left 2 ih
      _ = 2 ^ ((m + 20) + 1) := (pow_succ' 2 (m + 20)).symm
      _ = 2 ^ (m + 1 + 20) := by ring

/-- Elementary exponential dominance lemma: for every affine linear growth `A * d + B`,
there exists an explicit threshold `d₀` above which `(A * d + B)^4 < 5^d`. -/
theorem affine_pow_four_eventually_lt_five_pow (A B : ℕ) :
    ∃ d₀ : ℕ, ∀ d ≥ d₀, (A * d + B) ^ 4 < 5 ^ d := by
  let C : ℕ := A + B + 1
  let d₀ : ℕ := max 20 (C ^ 4)
  refine ⟨d₀, ?_⟩
  intro d hd
  have hd20 : 20 ≤ d := le_trans (le_max_left 20 (C ^ 4)) hd
  have hdC : C ^ 4 ≤ d := le_trans (le_max_right 20 (C ^ 4)) hd
  have hlin : A * d + B ≤ C * (d + 1) := by
    have hid : C * (d + 1) = (A * d + B) + (B * d + d + A + 1) := by
      dsimp [C]; ring
    omega
  have hpow4 : (A * d + B) ^ 4 ≤ C ^ 4 * (d + 1) ^ 4 := by
    calc (A * d + B) ^ 4 ≤ (C * (d + 1)) ^ 4 := Nat.pow_le_pow_left hlin 4
      _ = C ^ 4 * (d + 1) ^ 4 := Nat.mul_pow C (d + 1) 4
  have h_d1 : (d + 1) ^ 4 ≤ 2 ^ d := by
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hd20
    simpa [Nat.add_assoc] using succ_pow_four_le_two_pow_add20 m
  have h_C : C ^ 4 < 2 ^ d := by
    calc C ^ 4 < 2 ^ (C ^ 4) := nat_lt_two_pow (C ^ 4)
      _ ≤ 2 ^ d := Nat.pow_le_pow_right (by decide) hdC
  have h_d1_pos : 0 < (d + 1) ^ 4 := Nat.pow_pos (Nat.succ_pos d)
  have h4_le_5 : 4 ^ d ≤ 5 ^ d := Nat.pow_le_pow_left (by decide) d
  have h22 : 2 ^ d * 2 ^ d = 4 ^ d := by
    rw [← Nat.mul_pow 2 2 d]
  calc (A * d + B) ^ 4 ≤ C ^ 4 * (d + 1) ^ 4 := hpow4
    _ < 2 ^ d * (d + 1) ^ 4 := Nat.mul_lt_mul_of_pos_right h_C h_d1_pos
    _ ≤ 2 ^ d * 2 ^ d := Nat.mul_le_mul_left (2 ^ d) h_d1
    _ = 4 ^ d := h22
    _ ≤ 5 ^ d := h4_le_5

/-- **Universal Asymptotic Total-Operations Sub-`N^2.25` Theorem
(`hybrid_total_ops_eventually_below_n225`):**
For every fixed per-row hyperplane tap count `k : ℕ` and per-row residual count `e : ℕ`,
there exists `d₀ : ℕ` such that for all dimensions `d ≥ d₀`, the total scalar operation count
(additions + multiplications) satisfies `(hybridTotalOps d k e)^4 < (orderN d)^9`
(and consequently `(hybridPrunedTotalOps d k e)^4 < (orderN d)^9`). -/
theorem hybrid_total_ops_eventually_below_n225 (k e : ℕ) :
    ∃ d₀ : ℕ, ∀ d ≥ d₀,
      (hybridTotalOps d k e) ^ 4 < (orderN d) ^ 9 ∧
      (hybridPrunedTotalOps d k e) ^ 4 < (orderN d) ^ 9 := by
  obtain ⟨d₀, hd₀⟩ := affine_pow_four_eventually_lt_five_pow 20 (5 + 2 * k + 2 * e)
  refine ⟨d₀, ?_⟩
  intro d hd
  have hcore : (20 * d + (5 + 2 * k + 2 * e)) ^ 4 < 5 ^ d := hd₀ d hd
  have hN8_pos : 0 < (orderN d) ^ 8 := by
    unfold orderN
    positivity
  have hfac_lhs :
      (hybridTotalOps d k e) ^ 4 =
      (20 * d + (5 + 2 * k + 2 * e)) ^ 4 * (orderN d) ^ 8 := by
    unfold hybridTotalOps
    have h1 : 20 * d * (orderN d) ^ 2 + (5 + 2 * k + 2 * e) * (orderN d) ^ 2 =
        (20 * d + (5 + 2 * k + 2 * e)) * (orderN d) ^ 2 := by ring
    rw [h1, Nat.mul_pow]
    ring
  have hfac_rhs : (orderN d) ^ 9 = 5 ^ d * (orderN d) ^ 8 := by
    unfold orderN
    ring
  have htot : (hybridTotalOps d k e) ^ 4 < (orderN d) ^ 9 := by
    rw [hfac_lhs, hfac_rhs]
    exact Nat.mul_lt_mul_of_pos_right hcore hN8_pos
  have hpruned : (hybridPrunedTotalOps d k e) ^ 4 < (orderN d) ^ 9 :=
    lt_of_le_of_lt (Nat.pow_le_pow_left (hybridPrunedTotalOps_le_hybridTotalOps d k e) 4) htot
  exact ⟨htot, hpruned⟩

/-- **Universal Asymptotic Half-Gate Multiplication Theorem
(`hybrid_muls_eventually_below_half_n225`):**
For every fixed per-row tap count `k : ℕ` and per-row residual count `e : ℕ`,
there exists `d₀ : ℕ` such that for all `d ≥ d₀`, scalar multiplications lie strictly below
`N^(9/4) / 2`, certified in exact integers by `(2 * hybridMuls d k e)^4 < (orderN d)^9`. -/
theorem hybrid_muls_eventually_below_half_n225 (k e : ℕ) :
    ∃ d₀ : ℕ, ∀ d ≥ d₀, (2 * hybridMuls d k e) ^ 4 < (orderN d) ^ 9 := by
  obtain ⟨d₀, hd₀⟩ := affine_pow_four_eventually_lt_five_pow 0 (2 * (2 + k + e))
  refine ⟨d₀, ?_⟩
  intro d hd
  have hcore : (2 * (2 + k + e)) ^ 4 < 5 ^ d := by
    simpa using hd₀ d hd
  have hN8_pos : 0 < (orderN d) ^ 8 := by
    unfold orderN
    positivity
  have hfac_lhs :
      (2 * hybridMuls d k e) ^ 4 = (2 * (2 + k + e)) ^ 4 * (orderN d) ^ 8 := by
    unfold hybridMuls
    have h1 : 2 * ((2 + k + e) * (orderN d) ^ 2) = (2 * (2 + k + e)) * (orderN d) ^ 2 := by
      ring
    rw [h1, Nat.mul_pow]
    ring
  have hfac_rhs : (orderN d) ^ 9 = 5 ^ d * (orderN d) ^ 8 := by
    unfold orderN
    ring
  rw [hfac_lhs, hfac_rhs]
  exact Nat.mul_lt_mul_of_pos_right hcore hN8_pos

/-- **Universal Asymptotic Half-Gate Total-Operations Theorem
(`hybrid_total_ops_eventually_below_half_n225`):**
For every fixed per-row tap count `k : ℕ` and per-row residual count `e : ℕ`,
there exists `d₀ : ℕ` such that for all `d ≥ d₀`, ALL scalar operations
(additions + multiplications) lie strictly below `N^(9/4) / 2`, certified in exact integers by
`(2 * hybridTotalOps d k e)^4 < (orderN d)^9` and
`(2 * hybridPrunedTotalOps d k e)^4 < (orderN d)^9`. -/
theorem hybrid_total_ops_eventually_below_half_n225 (k e : ℕ) :
    ∃ d₀ : ℕ, ∀ d ≥ d₀,
      (2 * hybridTotalOps d k e) ^ 4 < (orderN d) ^ 9 ∧
      (2 * hybridPrunedTotalOps d k e) ^ 4 < (orderN d) ^ 9 := by
  obtain ⟨d₀, hd₀⟩ := affine_pow_four_eventually_lt_five_pow 40 (2 * (5 + 2 * k + 2 * e))
  refine ⟨d₀, ?_⟩
  intro d hd
  have hcore : (40 * d + 2 * (5 + 2 * k + 2 * e)) ^ 4 < 5 ^ d := hd₀ d hd
  have hN8_pos : 0 < (orderN d) ^ 8 := by
    unfold orderN
    positivity
  have hfac_lhs :
      (2 * hybridTotalOps d k e) ^ 4 =
      (40 * d + 2 * (5 + 2 * k + 2 * e)) ^ 4 * (orderN d) ^ 8 := by
    unfold hybridTotalOps
    have h1 : 2 * (20 * d * (orderN d) ^ 2 + (5 + 2 * k + 2 * e) * (orderN d) ^ 2) =
        (40 * d + 2 * (5 + 2 * k + 2 * e)) * (orderN d) ^ 2 := by ring
    rw [h1, Nat.mul_pow]
    ring
  have hfac_rhs : (orderN d) ^ 9 = 5 ^ d * (orderN d) ^ 8 := by
    unfold orderN
    ring
  have htot : (2 * hybridTotalOps d k e) ^ 4 < (orderN d) ^ 9 := by
    rw [hfac_lhs, hfac_rhs]
    exact Nat.mul_lt_mul_of_pos_right hcore hN8_pos
  have hle2 : 2 * hybridPrunedTotalOps d k e ≤ 2 * hybridTotalOps d k e :=
    Nat.mul_le_mul_left 2 (hybridPrunedTotalOps_le_hybridTotalOps d k e)
  have hpruned : (2 * hybridPrunedTotalOps d k e) ^ 4 < (orderN d) ^ 9 :=
    lt_of_le_of_lt (Nat.pow_le_pow_left hle2 4) htot
  exact ⟨htot, hpruned⟩

/-! ## Part 4: All-`n` Constant-Factor Radix-5 Zero-Padding -/

/-- Radix-5 padded dimension `max 1 ⌈log_5 n⌉`. -/
def paddedDim5 (n : ℕ) : ℕ := max 1 (Nat.clog 5 n)

/-- Radix-5 padded matrix order `5 ^ paddedDim5 n`. -/
def paddedOrder5 (n : ℕ) : ℕ := 5 ^ paddedDim5 n

/-- **All-`n` Radix-5 Padded Order Envelope (`paddedOrder5_bounds`):**
For every matrix dimension `n ≥ 2`, `n ≤ paddedOrder5 n < 5 * n`, bounding radix-5 zero-padding
overhead by a strict factor `< 5` in dimension (`< 25` in matrix area). -/
theorem paddedOrder5_bounds {n : ℕ} (hn : 2 ≤ n) :
    n ≤ paddedOrder5 n ∧ paddedOrder5 n < 5 * n := by
  have h1 : 1 < n := by omega
  have hpos : 1 ≤ Nat.clog 5 n := Nat.clog_pos (by decide) h1
  have hdim : paddedDim5 n = Nat.clog 5 n := Nat.max_eq_right hpos
  unfold paddedOrder5
  rw [hdim]
  refine ⟨Nat.le_pow_clog (by decide) n, ?_⟩
  let k : ℕ := Nat.clog 5 n - 1
  have hk : Nat.clog 5 n = k + 1 := by omega
  have hnot : ¬ (Nat.clog 5 n ≤ k) := by omega
  rw [Nat.clog_le_iff_le_pow (by decide)] at hnot
  have hlt : 5 ^ k < n := Nat.lt_of_not_ge hnot
  rw [hk, pow_succ']
  omega

/-- Zero-padded embedding of an `m × n` matrix into an ambient `M × K` matrix. -/
def zeroPadMatrix {R : Type*} [Zero R] {m n : ℕ} (M K : ℕ)
    (A : Matrix (Fin m) (Fin n) R) : Matrix (Fin M) (Fin K) R :=
  Matrix.of fun i j =>
    if hi : i.val < m then
      if hj : j.val < n then A ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0
    else 0

/-- **Lossless Zero-Padded Matrix Product Extraction (`zeroPadded_matmul_extract_exact`):**
Over every `Semiring R`, multiplying the zero-padded `M × K` and `K × P` embeddings of `A` and `B`
(`m ≤ M`, `n ≤ K`, `p ≤ P`) and restricting to the top-left `m × p` block recovers `(A * B) i j` identically. -/
theorem zeroPadded_matmul_extract_exact {R : Type*} [Semiring R]
    {m n p M K P : ℕ} (hm : m ≤ M) (hn : n ≤ K) (hp : p ≤ P)
    (A : Matrix (Fin m) (Fin n) R) (B : Matrix (Fin n) (Fin p) R)
    (i : Fin m) (j : Fin p) :
    (zeroPadMatrix M K A * zeroPadMatrix K P B)
      ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩
      ⟨j.val, Nat.lt_of_lt_of_le j.isLt hp⟩ = (A * B) i j := by
  rw [Matrix.mul_apply, Matrix.mul_apply]
  let S : Finset (Fin K) := (Finset.univ : Finset (Fin K)).filter (fun k => k.val < n)
  have hsub :
      (∑ k : Fin K,
        zeroPadMatrix M K A ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩ k *
          zeroPadMatrix K P B k ⟨j.val, Nat.lt_of_lt_of_le j.isLt hp⟩) =
      ∑ k ∈ S,
        zeroPadMatrix M K A ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩ k *
          zeroPadMatrix K P B k ⟨j.val, Nat.lt_of_lt_of_le j.isLt hp⟩ := by
    symm
    apply Finset.sum_subset (Finset.subset_univ S)
    intro k _ hknot
    have hkn : ¬ (k.val < n) := fun hlt => hknot (Finset.mem_filter.mpr ⟨Finset.mem_univ k, hlt⟩)
    simp [zeroPadMatrix, i.isLt, hkn]
  rw [hsub]
  symm
  apply Finset.sum_bij (fun (k : Fin n) _ => (⟨k.val, Nat.lt_of_lt_of_le k.isLt hn⟩ : Fin K))
  · intro k _
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, k.isLt⟩
  · intro k₁ _ k₂ _ heq
    exact Fin.ext (congrArg (Fin.val : Fin K → ℕ) heq)
  · intro k hk
    have hlt : k.val < n := (Finset.mem_filter.mp hk).2
    exact ⟨⟨k.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩
  · intro k _
    simp [zeroPadMatrix, i.isLt, j.isLt, k.isLt]

/-- **All-`n` Padded `k`-Tap Multiplication Constant-Factor Envelope (`paddedOrder5_ktap_muls_lt`):**
For every `n ≥ 2`, `k * (paddedOrder5 n)^2 ≤ 25 * k * n^2` (and strictly `< 25 * k * n^2` whenever `0 < k`),
extending the `O(n^2)` `k`-tap multiplication bound from exact powers `5^d` to arbitrary `n`. -/
theorem paddedOrder5_ktap_muls_lt {n k : ℕ} (hn : 2 ≤ n) :
    k * (paddedOrder5 n) ^ 2 ≤ 25 * k * n ^ 2 ∧
    (0 < k → k * (paddedOrder5 n) ^ 2 < 25 * k * n ^ 2) := by
  have hb := (paddedOrder5_bounds hn).2
  have hsq_lt : (paddedOrder5 n) ^ 2 < (5 * n) ^ 2 :=
    Nat.pow_lt_pow_left hb (by decide : 2 ≠ 0)
  have h25 : (5 * n) ^ 2 = 25 * n ^ 2 := by ring
  rw [h25] at hsq_lt
  have hmul_eq : k * (25 * n ^ 2) = 25 * k * n ^ 2 := by ring
  refine ⟨?_, ?_⟩
  · rw [← hmul_eq]
    exact Nat.mul_le_mul_left k (Nat.le_of_lt hsq_lt)
  · intro hk
    rw [← hmul_eq]
    exact Nat.mul_lt_mul_of_pos_left hsq_lt hk

/-! ## Part 5: Arbitrary-Dense-Base Two-Sided Continued Products & Inner-Coordinate Frame Shears -/

/-- **Arbitrary-Dense-Base Two-Sided Continued Product Identity (`two_sided_continued_product_exact`):**
Over every `CommRing R`, updating both dense operands `A ← A + U * V^T` (rank `r`) and
`B ← B + S * T^T` (rank `s`) updates their dense product `A * B` via thin `O((r + s) N^2)` block products. -/
theorem two_sided_continued_product_exact {R : Type*} [CommRing R] {N r s : ℕ}
    (A B : Matrix (Fin N) (Fin N) R)
    (U V : Matrix (Fin N) (Fin r) R)
    (S T : Matrix (Fin N) (Fin s) R) :
    (A + U * V.transpose) * (B + S * T.transpose) =
      A * B + U * (V.transpose * B) + (A * S + U * (V.transpose * S)) * T.transpose := by
  simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc, add_assoc]

/-- **Full-Rank Inner-Coordinate Frame Shear Product Invariance (`inner_frame_shear_product_invariant`):**
Over every `CommRing R`, shearing the inner contraction coordinate by any right-left inverse pair
`E_inv * E = 1` preserves `(A * E_inv) * (E * B) = A * B` identically. -/
theorem inner_frame_shear_product_invariant {R : Type*} [CommRing R] {N : ℕ}
    (A B E E_inv : Matrix (Fin N) (Fin N) R) (hE : E_inv * E = 1) :
    (A * E_inv) * (E * B) = A * B := by
  calc (A * E_inv) * (E * B)
      = A * ((E_inv * E) * B) := by simp only [Matrix.mul_assoc]
    _ = A * B := by rw [hE, Matrix.one_mul]

/-- **Sheared Two-Sided Continued Product Identity (`sheared_two_sided_continued_product_exact`):**
Combining inner-frame shearing `A₀ = A * E_inv`, `B₀ = E * B` (`E_inv * E = 1`) with two-sided
low-rank updates `(U * V^T, S * T^T)` preserves the exact unsheared base product `A * B` plus thin updates. -/
theorem sheared_two_sided_continued_product_exact {R : Type*} [CommRing R] {N r s : ℕ}
    (A B E E_inv A₀ B₀ : Matrix (Fin N) (Fin N) R)
    (U V : Matrix (Fin N) (Fin r) R)
    (S T : Matrix (Fin N) (Fin s) R)
    (hE : E_inv * E = 1)
    (hA₀ : A₀ = A * E_inv)
    (hB₀ : B₀ = E * B) :
    (A₀ + U * V.transpose) * (B₀ + S * T.transpose) =
      A * B + U * (V.transpose * B₀) + (A₀ * S + U * (V.transpose * S)) * T.transpose := by
  have hAB : A₀ * B₀ = A * B := by
    rw [hA₀, hB₀]
    exact inner_frame_shear_product_invariant A B E E_inv hE
  rw [two_sided_continued_product_exact, hAB]

/-- Exact scalar multiplication count `3 * (r + s) * N^2 + 2 * r * s * N` of one two-sided
rank-`(r, s)` continued-product step (including state refresh `A₀ ← A₀ + U V^T`, `B₀ ← B₀ + S T^T`). -/
def continuedUpdateMuls (N r s : ℕ) : ℕ :=
  3 * (r + s) * N ^ 2 + 2 * r * s * N

/-- **Closed-Form Sub-Product Sum for Continued Updates (`continued_product_update_muls_closed_form`):**
Summing the scalar multiplications of `V^T B₀`, `U (V^T B₀)`, `U V^T` (`3 r N^2`),
`A₀ S`, `(A₀ S + U (V^T S)) T^T`, `S T^T` (`3 s N^2`), and `V^T S`, `U (V^T S)` (`2 r s N`)
equals `continuedUpdateMuls N r s`. -/
theorem continued_product_update_muls_closed_form (N r s : ℕ) :
    (r * N ^ 2 + r * N ^ 2 + r * N ^ 2) +
    (s * N ^ 2 + s * N ^ 2 + s * N ^ 2) +
    (r * s * N + r * s * N) = continuedUpdateMuls N r s := by
  unfold continuedUpdateMuls
  ring

/-- **Per-Step Continued-Product Sub-`(1/2) N^2.25` Dominance (`continued_product_update_eventually_below_half_n225`):**
For every fixed rank pair `(r, s)`, there exists `N₀` such that for all `N ≥ N₀`,
`(2 * continuedUpdateMuls N r s)^4 < N^9` (`continuedUpdateMuls N r s < N^(9/4) / 2`). -/
theorem continued_product_update_eventually_below_half_n225 (r s : ℕ) :
    ∃ N₀ : ℕ, ∀ N ≥ N₀, (2 * continuedUpdateMuls N r s) ^ 4 < N ^ 9 := by
  let C : ℕ := 2 * (3 * (r + s) + 2 * r * s) + 1
  let N₀ : ℕ := C ^ 4 + 1
  refine ⟨N₀, ?_⟩
  intro N hN
  have hN1 : 1 ≤ N := by dsimp [N₀] at hN; omega
  have hN8_pos : 0 < N ^ 8 := Nat.pow_pos (by omega : 0 < N)
  have hC_lt : C ^ 4 < N := by dsimp [N₀] at hN; omega
  have hN_le_sq : N ≤ N ^ 2 := by
    calc N = N * 1 := (Nat.mul_one N).symm
      _ ≤ N * N := Nat.mul_le_mul_left N hN1
      _ = N ^ 2 := (sq N).symm
  have hupd : 2 * continuedUpdateMuls N r s ≤ C * N ^ 2 := by
    unfold continuedUpdateMuls
    have h1 : 2 * r * s * N ≤ 2 * r * s * N ^ 2 := Nat.mul_le_mul_left (2 * r * s) hN_le_sq
    calc 2 * (3 * (r + s) * N ^ 2 + 2 * r * s * N)
        ≤ 2 * (3 * (r + s) * N ^ 2 + 2 * r * s * N ^ 2) :=
          Nat.mul_le_mul_left 2 (Nat.add_le_add_left h1 _)
      _ = (2 * (3 * (r + s) + 2 * r * s)) * N ^ 2 := by ring
      _ ≤ C * N ^ 2 := Nat.mul_le_mul_right (N ^ 2) (by dsimp [C]; omega)
  calc (2 * continuedUpdateMuls N r s) ^ 4
      ≤ (C * N ^ 2) ^ 4 := Nat.pow_le_pow_left hupd 4
    _ = C ^ 4 * N ^ 8 := by ring
    _ < N * N ^ 8 := Nat.mul_lt_mul_of_pos_right hC_lt hN8_pos
    _ = N ^ 9 := by ring

/-! ## Part 6: Universal Degree-3 Port-Connector Operator & Schur-Woodbury Linear Solve -/

/-- Matrix order `N = 2 n^2 - n` of the universal degree-3 port-connector graph of an `n × n` input. -/
def portGraphOrder (n : ℕ) : ℕ := 2 * n ^ 2 - n

/-- Exact directed nonzero edge count `5 n^2 - 4 n` (`n^2` port pairs + `4 n (n - 1)` connector incidences). -/
def portGraphEdges (n : ℕ) : ℕ := 5 * n ^ 2 - 4 * n

/-- **Universal Degree-3 Port-Connector Order Decomposition (`portGraphOrder_eq`):**
For every `n : ℕ`, `portGraphOrder n = n^2 + n * (n - 1)` (`n^2` external ports plus `n (n - 1)`
degree-2 chain connectors), and `portGraphEdges n ≤ 3 * portGraphOrder n` (maximum row/column degree `3`). -/
theorem portGraphOrder_eq (n : ℕ) :
    portGraphOrder n = n ^ 2 + n * (n - 1) ∧
    portGraphEdges n ≤ 3 * portGraphOrder n := by
  rcases n with _ | m
  · simp [portGraphOrder, portGraphEdges]
  · simp only [portGraphOrder, portGraphEdges, Nat.add_sub_cancel]
    have h1 : 2 * (m + 1) ^ 2 = (m + 1) ^ 2 + (m + 1) * m + (m + 1) := by ring
    have h2 : 5 * (m + 1) ^ 2 = (5 * m ^ 2 + 6 * m + 1) + 4 * (m + 1) := by ring
    have h3 : 3 * ((m + 1) ^ 2 + (m + 1) * m) = 6 * m ^ 2 + 9 * m + 3 := by ring
    omega

/-- **Port-Connector Sparse Edge Envelope (`portGraph_sparse_edges_vs_dense`):**
1. For every `n : ℕ`, `5 * n ^ 2 - 4 * n ≤ 3 * portGraphOrder n` (`portGraphEdges n ≤ 3 * portGraphOrder n`).
2. For all `n ≥ 3` (`N ≥ 15`), `portGraphEdges n < (portGraphOrder n) ^ 2`.
3. For all `n ≥ 14` (`N ≥ 378`), `250 * (3 * portGraphOrder n) < 2 * (portGraphOrder n) ^ 2`, and
   for all `n ≥ 20` (`N ≥ 780`), `250 * (3 * portGraphOrder n) < (portGraphOrder n) ^ 2`
   (with concrete instances `portGraphOrder 32 = 2016`, `portGraphEdges 32 = 4992` and
   `portGraphOrder 64 = 8128`, `portGraphEdges 64 = 20224`). -/
theorem portGraph_sparse_edges_vs_dense :
    (∀ n : ℕ, 5 * n ^ 2 - 4 * n ≤ 3 * portGraphOrder n) ∧
    (∀ n ≥ 3, portGraphEdges n < (portGraphOrder n) ^ 2) ∧
    (∀ n ≥ 14, 250 * (3 * portGraphOrder n) < 2 * (portGraphOrder n) ^ 2) ∧
    (∀ n ≥ 20, 250 * (3 * portGraphOrder n) < (portGraphOrder n) ^ 2) ∧
    portGraphOrder 32 = 2016 ∧
    portGraphEdges 32 = 4992 ∧
    portGraphOrder 64 = 8128 ∧
    portGraphEdges 64 = 20224 := by
  refine ⟨fun n => (portGraphOrder_eq n).2, ?_, ?_, ?_, by decide, by decide, by decide, by decide⟩
  · intro n hn
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
    have hord : portGraphOrder (k + 3) = 2 * k ^ 2 + 11 * k + 15 := by
      unfold portGraphOrder
      have hsplit : 2 * (k + 3) ^ 2 = (2 * k ^ 2 + 11 * k + 15) + (k + 3) := by ring
      omega
    have hedg : portGraphEdges (k + 3) = 5 * k ^ 2 + 26 * k + 33 := by
      unfold portGraphEdges
      have hsplit : 5 * (k + 3) ^ 2 = (5 * k ^ 2 + 26 * k + 33) + 4 * (k + 3) := by ring
      omega
    rw [hord, hedg]
    have hdiff : (2 * k ^ 2 + 11 * k + 15) ^ 2 =
        (5 * k ^ 2 + 26 * k + 33) +
        (4 * k ^ 4 + 44 * k ^ 3 + 176 * k ^ 2 + 304 * k + 192) := by ring
    omega
  · intro n hn
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
    have hord : portGraphOrder (k + 14) = 2 * k ^ 2 + 55 * k + 378 := by
      unfold portGraphOrder
      have hsplit : 2 * (k + 14) ^ 2 = (2 * k ^ 2 + 55 * k + 378) + (k + 14) := by ring
      omega
    rw [hord]
    have hdiff : 2 * (2 * k ^ 2 + 55 * k + 378) ^ 2 =
        250 * (3 * (2 * k ^ 2 + 55 * k + 378)) +
        (8 * k ^ 4 + 440 * k ^ 3 + 7574 * k ^ 2 + 41910 * k + 2268) := by ring
    omega
  · intro n hn
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
    have hord : portGraphOrder (k + 20) = 2 * k ^ 2 + 79 * k + 780 := by
      unfold portGraphOrder
      have hsplit : 2 * (k + 20) ^ 2 = (2 * k ^ 2 + 79 * k + 780) + (k + 20) := by ring
      omega
    rw [hord]
    have hdiff : (2 * k ^ 2 + 79 * k + 780) ^ 2 =
        250 * (3 * (2 * k ^ 2 + 79 * k + 780)) +
        (4 * k ^ 4 + 316 * k ^ 3 + 7861 * k ^ 2 + 63990 * k + 23400) := by ring
    omega

/-- **Exact Rank-`r` Woodbury / Port-Background Linear Solve Identity (`woodbury_port_background_solve_exact`):**
Over every `CommRing R`, if `E *ᵥ z = b`, `E * R_resp = U`, and `(1 + V^T * R_resp) *ᵥ w = V^T *ᵥ z`,
then `x = z - R_resp *ᵥ w` satisfies `(E + U * V^T) *ᵥ x = b` identically. -/
theorem woodbury_port_background_solve_exact {R : Type*} [CommRing R] {N r : ℕ}
    (E : Matrix (Fin N) (Fin N) R)
    (U V R_resp : Matrix (Fin N) (Fin r) R)
    (b z : Fin N → R) (w : Fin r → R)
    (hz : E.mulVec z = b)
    (hR : E * R_resp = U)
    (hw : (1 + V.transpose * R_resp).mulVec w = V.transpose.mulVec z) :
    (E + U * V.transpose).mulVec (z - R_resp.mulVec w) = b := by
  have hVt : V.transpose.mulVec (z - R_resp.mulVec w) = w := by
    rw [Matrix.mulVec_sub, Matrix.mulVec_mulVec, ← hw, Matrix.add_mulVec, Matrix.one_mulVec,
      add_sub_cancel_right]
  rw [Matrix.add_mulVec, Matrix.mulVec_sub, Matrix.mulVec_mulVec, hR, hz,
    ← Matrix.mulVec_mulVec, hVt, sub_add_cancel]

/-- **Bidiagonal Connector Forward-Substitution Recurrence (`bidiag_connector_recurrence_exact`):**
Over every `CommRing R`, along a length-`m` connector chain with `c 0 = 0`,
`c (k + 1) = ratio k * c k + rinv k * t k`, `h (k + 1) = ratio k * h k`,
`c_left k + c_right k * ratio k = 0`, and `c_right k * rinv k = 1`, the affine port assignment
`p k = h k * a + c k` satisfies `p 0 = h 0 * a` and every connector equation
`c_left k * p k + c_right k * p (k + 1) = t k` for all `k < m` and every initial port scalar `a : R`. -/
theorem bidiag_connector_recurrence_exact {R : Type*} [CommRing R]
    (m : ℕ) (c h c_left c_right ratio rinv t : ℕ → R) (a : R)
    (hc0 : c 0 = 0)
    (hc_rec : ∀ k < m, c (k + 1) = ratio k * c k + rinv k * t k)
    (hh_rec : ∀ k < m, h (k + 1) = ratio k * h k)
    (h_elim : ∀ k < m, c_left k + c_right k * ratio k = 0)
    (h_rinv : ∀ k < m, c_right k * rinv k = 1) :
    h 0 * a + c 0 = h 0 * a ∧
    ∀ k < m, c_left k * (h k * a + c k) + c_right k * (h (k + 1) * a + c (k + 1)) = t k := by
  refine ⟨by rw [hc0, add_zero], ?_⟩
  intro k hk
  rw [hh_rec k hk, hc_rec k hk]
  calc c_left k * (h k * a + c k) + c_right k * (ratio k * h k * a + (ratio k * c k + rinv k * t k))
      = (c_left k + c_right k * ratio k) * (h k * a + c k) + (c_right k * rinv k) * t k := by ring
    _ = 0 * (h k * a + c k) + 1 * t k := by rw [h_elim k hk, h_rinv k hk]
    _ = t k := by ring

/-! ## Part 7: Unimodular Unit-Shear Full-Rank Perturbation Blocks (`2 × 2`, `3 × 3`, and All `N ≥ 2`) -/

/-- Elementary unit row-addition shear `I_n + E_{p, q}` over any `CommRing R`
(adds row `q` into row `p` in `0` multiplications when `p ≠ q`). -/
def unitShear {R : Type*} [CommRing R] {n : ℕ} (p q : Fin n) : Matrix (Fin n) (Fin n) R :=
  1 + Matrix.of (fun i j => if i = p ∧ j = q then 1 else 0)

/-- 2-shear unimodular `2 × 2` block `E_2 = !![2, 1; 1, 1]`. -/
def unitShearBlock2 {R : Type*} [CommRing R] : Matrix (Fin 2) (Fin 2) R :=
  !![2, 1; 1, 1]

/-- 4-shear unimodular `3 × 3` block `E_3 = !![2, 2, 1; 0, 1, 1; 1, 1, 1]`. -/
def unitShearBlock3 {R : Type*} [CommRing R] : Matrix (Fin 3) (Fin 3) R :=
  !![2, 2, 1; 0, 1, 1; 1, 1, 1]

/-- **Unimodular 2-Shear `2 × 2` Block with Unimodular Perturbation
(`unitShear2_unimodular_and_fullRankDiff`):**
Over every `CommRing R`, `unitShearBlock2 = unitShear 0 1 * unitShear 1 0` is a product of
two off-diagonal unit shears satisfying `det(E_2) = 1` and `det(E_2 - I_2) = -1`
(so both `E_2` and `E_2 - I_2` have unit determinants over `ℤ` and every commutative ring). -/
theorem unitShear2_unimodular_and_fullRankDiff {R : Type*} [CommRing R] :
    (0 : Fin 2) ≠ 1 ∧
    unitShearBlock2 (R := R) = unitShear 0 1 * unitShear 1 0 ∧
    (unitShearBlock2 (R := R)).det = 1 ∧
    (unitShearBlock2 (R := R) - 1).det = -1 ∧
    IsUnit (unitShearBlock2 (R := R)).det ∧
    IsUnit (unitShearBlock2 (R := R) - 1).det := by
  have hfac : unitShearBlock2 (R := R) = unitShear 0 1 * unitShear 1 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [unitShearBlock2, unitShear, Matrix.mul_apply, Fin.sum_univ_two] <;>
      ring
  have hdet : (unitShearBlock2 (R := R)).det = 1 := by
    rw [Matrix.det_fin_two]
    simp [unitShearBlock2]
    norm_num
  have hdiff : (unitShearBlock2 (R := R) - 1).det = -1 := by
    rw [Matrix.det_fin_two]
    simp [unitShearBlock2]
  refine ⟨by decide, hfac, hdet, hdiff, ?_, ?_⟩
  · rw [hdet]
    exact isUnit_one
  · rw [hdiff]
    exact isUnit_one.neg

/-- **Unimodular 4-Shear `3 × 3` Block with Unimodular Perturbation
(`unitShear3_unimodular_and_fullRankDiff`):**
Over every `CommRing R`,
`unitShearBlock3 = unitShear 0 2 * unitShear 2 0 * unitShear 1 2 * unitShear 0 1`
is a product of four off-diagonal unit shears satisfying `det(E_3) = 1` and `det(E_3 - I_3) = 1`
(so both `E_3` and `E_3 - I_3` have determinant `+1` over `ℤ` and every commutative ring). -/
theorem unitShear3_unimodular_and_fullRankDiff {R : Type*} [CommRing R] :
    (0 : Fin 3) ≠ 2 ∧ (2 : Fin 3) ≠ 0 ∧ (1 : Fin 3) ≠ 2 ∧ (0 : Fin 3) ≠ 1 ∧
    unitShearBlock3 (R := R) =
      unitShear 0 2 * unitShear 2 0 * unitShear 1 2 * unitShear 0 1 ∧
    (unitShearBlock3 (R := R)).det = 1 ∧
    (unitShearBlock3 (R := R) - 1).det = 1 ∧
    IsUnit (unitShearBlock3 (R := R)).det ∧
    IsUnit (unitShearBlock3 (R := R) - 1).det := by
  have hfac :
      unitShearBlock3 (R := R) =
        unitShear 0 2 * unitShear 2 0 * unitShear 1 2 * unitShear 0 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [unitShearBlock3, unitShear, Matrix.mul_apply, Fin.sum_univ_three] <;>
      ring
  have hdet : (unitShearBlock3 (R := R)).det = 1 := by
    rw [Matrix.det_fin_three]
    simp [unitShearBlock3]
    norm_num
  have hdiff : (unitShearBlock3 (R := R) - 1).det = 1 := by
    rw [Matrix.det_fin_three]
    simp [unitShearBlock3]
  refine ⟨by decide, by decide, by decide, by decide, hfac, hdet, hdiff, ?_, ?_⟩
  · rw [hdet]
    exact isUnit_one
  · rw [hdiff]
    exact isUnit_one

/-- **All-Dimension `N ≥ 2` Decomposition into `2 × 2` and `3 × 3` Unimodular Shear Blocks
(`every_dim_ge_two_two_three_block_decomp`):**
Every dimension `N ≥ 2` decomposes into `a` blocks of order `2` and `b` blocks of order `3`
(`N = 2 * a + 3 * b`) with `a + 2 * b ≤ N` and total unit-shear count `2 * a + 4 * b ≤ (4 / 3) * N`
(`3 * (2 * a + 4 * b) ≤ 4 * N`). -/
theorem every_dim_ge_two_two_three_block_decomp (N : ℕ) (hN : 2 ≤ N) :
    ∃ a b : ℕ, N = 2 * a + 3 * b ∧ a + 2 * b ≤ N ∧ 3 * (2 * a + 4 * b) ≤ 4 * N := by
  by_cases heven : N % 2 = 0
  · refine ⟨N / 2, 0, by omega, by omega, by omega⟩
  · refine ⟨(N - 3) / 2, 1, by omega, by omega, by omega⟩

private theorem isUnit_mul_left_cancel_iff {R : Type*} [CommRing R] {u x : R} (hu : IsUnit u) :
    IsUnit (u * x) ↔ IsUnit x := by
  refine ⟨fun hux => ?_, fun hx => hu.mul hx⟩
  obtain ⟨u', rfl⟩ := hu
  have h1 : IsUnit ((↑u'⁻¹ : R) * (↑u' * x)) := u'⁻¹.isUnit.mul hux
  rwa [← mul_assoc, Units.inv_mul, one_mul] at h1

/-- **Full-Rank / Invertibility Preservation of Paired Unimodular Shear Perturbations
(`unimodular_shear_perturbation_det_exact`):**
Over every `CommRing R`, whenever `E_inv * E = 1` and `IsUnit (E - 1).det`:
1. `ΔB = E * B - B = (E - 1) * B` and `ΔA = A * E_inv - A = -(A * E_inv * (E - 1))`,
2. `(E * B - B).det = (E - 1).det * B.det`, and
3. `IsUnit (E * B - B).det ↔ IsUnit B.det` and `IsUnit (A * E_inv - A).det ↔ IsUnit A.det`. -/
theorem unimodular_shear_perturbation_det_exact {R : Type*} [CommRing R] {N : ℕ}
    (A B E E_inv : Matrix (Fin N) (Fin N) R)
    (hE : E_inv * E = 1)
    (hdetDiff : IsUnit (E - 1).det) :
    E * B - B = (E - 1) * B ∧
    A * E_inv - A = -(A * E_inv * (E - 1)) ∧
    (E * B - B).det = (E - 1).det * B.det ∧
    (IsUnit (E * B - B).det ↔ IsUnit B.det) ∧
    (IsUnit (A * E_inv - A).det ↔ IsUnit A.det) := by
  have hdB : E * B - B = (E - 1) * B := by
    rw [Matrix.sub_mul, Matrix.one_mul]
  have hdA_pos : A * E_inv - A = A * E_inv * (1 - E) := by
    rw [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_assoc, hE, Matrix.mul_one]
  have hdA : A * E_inv - A = -(A * E_inv * (E - 1)) := by
    have hneg : (1 - E : Matrix (Fin N) (Fin N) R) = -(E - 1) := by abel
    rw [hdA_pos, hneg, Matrix.mul_neg]
  have hdet_dB : (E * B - B).det = (E - 1).det * B.det := by
    rw [hdB, Matrix.det_mul]
  have hunit_Einv : IsUnit E_inv.det := by
    have hmul1 : E_inv.det * E.det = 1 := by
      rw [← Matrix.det_mul, hE, Matrix.det_one]
    exact ⟨⟨E_inv.det, E.det, hmul1, by rw [mul_comm]; exact hmul1⟩, rfl⟩
  have hunit_1subE : IsUnit (1 - E).det := by
    have hneg : (1 - E : Matrix (Fin N) (Fin N) R) = (-1 : R) • (E - 1) := by
      ext i j
      simp
    rw [hneg, Matrix.det_smul, Fintype.card_fin]
    exact ((isUnit_one.neg).pow N).mul hdetDiff
  refine ⟨hdB, hdA, hdet_dB, ?_, ?_⟩
  · rw [hdet_dB]
    exact isUnit_mul_left_cancel_iff hdetDiff
  · rw [hdA_pos, Matrix.det_mul, Matrix.det_mul, mul_assoc, mul_comm A.det]
    exact isUnit_mul_left_cancel_iff (hunit_Einv.mul hunit_1subE)

/-! ## Part 8: Small-`N` Generic-Base Continued-Update Crossings, Growing-Rank Amortization & Block-Tiled Radix-5 Zero-Padding -/

/-- Alias matching `continuedProductUpdateMuls` notation for `continuedUpdateMuls`. -/
abbrev continuedProductUpdateMuls (N r s : ℕ) : ℕ :=
  continuedUpdateMuls N r s

/-- Exact scalar multiplication count `2 * (r + s) * N^2 + 2 * r * s * N` of one two-sided
rank-`(r, s)` continued-product evaluation without in-place dense base refresh (`refresh = 0`). -/
def continuedUpdateNoRefreshMuls (N r s : ℕ) : ℕ :=
  2 * (r + s) * N ^ 2 + 2 * r * s * N

/-- **Small-`N` Unrefreshed Rank-`(1, 1)` Sub-`N^2.25` Crossing at `d = 4` (`N = 625`) and Sharp
Threshold `N = 258` (`continued_product_r1_refresh0_below_n225_d4`):**
Without in-place base refresh (`refresh = 0`), rank-`(1, 1)` continued updates execute
`continuedUpdateNoRefreshMuls N 1 1 = 4 * N^2 + 2 * N` multiplications (`1,563,750` at `N = 625`),
crossing strictly below `N^(9/4)` at `N = 625` (`d = 4`) and for every integer `N ≥ 258`
(with `N = 258` sharp for the full `4 * N^2 + 2 * N` count since `257^9 ≤ (4 * 257^2 + 2 * 257)^4`,
while the leading `4 * N^2` term crosses at `N = 257`: `(4 * 257^2)^4 < 257^9`). -/
theorem continued_product_r1_refresh0_below_n225_d4 :
    continuedUpdateNoRefreshMuls 625 1 1 = 1563750 ∧
    4 * 625 ^ 2 + 2 * 625 = 1563750 ∧
    (4 * 625 ^ 2 + 2 * 625) ^ 4 < 625 ^ 9 ∧
    (4 * 257 ^ 2) ^ 4 < 257 ^ 9 ∧
    257 ^ 9 ≤ (4 * 257 ^ 2 + 2 * 257) ^ 4 ∧
    (4 * 258 ^ 2 + 2 * 258) ^ 4 < 258 ^ 9 ∧
    ∀ N ≥ 258, (continuedUpdateNoRefreshMuls N 1 1) ^ 4 < N ^ 9 := by
  refine ⟨by norm_num [continuedUpdateNoRefreshMuls], by norm_num, by norm_num, by norm_num,
    by norm_num, by norm_num, ?_⟩
  intro N hN
  have hN4_pos : 0 < N ^ 4 := Nat.pow_pos (by omega : 0 < N)
  have hfac_lhs : (continuedUpdateNoRefreshMuls N 1 1) ^ 4 = (4 * N + 2) ^ 4 * N ^ 4 := by
    unfold continuedUpdateNoRefreshMuls
    ring
  have hfac_rhs : N ^ 9 = N ^ 5 * N ^ 4 := by ring
  rw [hfac_lhs, hfac_rhs]
  apply Nat.mul_lt_mul_of_pos_right _ hN4_pos
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
  have hgap : (k + 258) ^ 5 =
      (4 * (k + 258) + 2) ^ 4 +
      (k ^ 5 + 1034 * k ^ 4 + 400936 * k ^ 3 + 69096144 * k ^ 2 + 4465713616 * k + 43100432) := by
    ring
  omega

/-- **Small-`N` Refreshed Rank-`(1, 1)` Sub-`N^2.25` Crossing at `d = 5` (`N = 3,125`) and Sharp
Thresholds `N = 1,298` and `N = 20,738` (`continued_product_r1_refresh1_below_n225_d5`):**
With in-place base refresh (`refresh = 1`), rank-`(1, 1)` continued updates execute
`continuedProductUpdateMuls N 1 1 = 6 * N^2 + 2 * N` multiplications (`58,600,000` at `N = 3,125`),
crossing strictly below `N^(9/4)` at `N = 3,125` (`d = 5`) and for every `N ≥ 1,298`
(sharp since `1297^9 ≤ (continuedProductUpdateMuls 1297 1 1)^4`), and strictly below
`(1/2) * N^(9/4)` for every `N ≥ 20,738` (sharp at `N = 20,737`). -/
theorem continued_product_r1_refresh1_below_n225_d5 :
    continuedProductUpdateMuls 3125 1 1 = 58600000 ∧
    (continuedProductUpdateMuls 3125 1 1) ^ 4 < 3125 ^ 9 ∧
    1297 ^ 9 ≤ (continuedProductUpdateMuls 1297 1 1) ^ 4 ∧
    (continuedProductUpdateMuls 1298 1 1) ^ 4 < 1298 ^ 9 ∧
    (∀ N ≥ 1298, (continuedProductUpdateMuls N 1 1) ^ 4 < N ^ 9) ∧
    20737 ^ 9 ≤ (2 * continuedProductUpdateMuls 20737 1 1) ^ 4 ∧
    (∀ N ≥ 20738, (2 * continuedProductUpdateMuls N 1 1) ^ 4 < N ^ 9) := by
  refine ⟨by norm_num [continuedProductUpdateMuls, continuedUpdateMuls],
    by norm_num [continuedProductUpdateMuls, continuedUpdateMuls],
    by norm_num [continuedProductUpdateMuls, continuedUpdateMuls],
    by norm_num [continuedProductUpdateMuls, continuedUpdateMuls],
    ?_,
    by norm_num [continuedProductUpdateMuls, continuedUpdateMuls],
    ?_⟩
  · intro N hN
    have hN4_pos : 0 < N ^ 4 := Nat.pow_pos (by omega : 0 < N)
    have hfac_lhs : (continuedProductUpdateMuls N 1 1) ^ 4 = (6 * N + 2) ^ 4 * N ^ 4 := by
      unfold continuedProductUpdateMuls continuedUpdateMuls
      ring
    have hfac_rhs : N ^ 9 = N ^ 5 * N ^ 4 := by ring
    rw [hfac_lhs, hfac_rhs]
    apply Nat.mul_lt_mul_of_pos_right _ hN4_pos
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
    have hgap : (k + 1298) ^ 5 =
        (6 * (k + 1298) + 2) ^ 4 +
        (k ^ 5 + 5194 * k ^ 4 + 10117480 * k ^ 3 + 8760990320 * k ^ 2 +
          2847323256080 * k + 1896752093968) := by
      ring
    omega
  · intro N hN
    have hN4_pos : 0 < N ^ 4 := Nat.pow_pos (by omega : 0 < N)
    have hfac_lhs : (2 * continuedProductUpdateMuls N 1 1) ^ 4 = (12 * N + 4) ^ 4 * N ^ 4 := by
      unfold continuedProductUpdateMuls continuedUpdateMuls
      ring
    have hfac_rhs : N ^ 9 = N ^ 5 * N ^ 4 := by ring
    rw [hfac_lhs, hfac_rhs]
    apply Nat.mul_lt_mul_of_pos_right _ hN4_pos
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
    have hgap : (k + 20738) ^ 5 =
        (12 * (k + 20738) + 4) ^ 4 +
        (k ^ 5 + 82954 * k ^ 4 + 2580526120 * k ^ 3 + 35678163018320 * k ^ 2 +
          184991275608345680 * k + 123321569883451168) := by
      ring
    omega

/-- **Unrefreshed Rank-`(1, 1)` Sub-`(1/2) N^2.25` Crossing at `d = 6` (`N = 15,625`) and Sharp
Threshold `N = 4,098` (`continued_product_r1_refresh0_below_half_n225_d6`):**
At `N = 15,625` (`d = 6`), unrefreshed rank-`(1, 1)` update multiplications
`4 * 15625^2 + 2 * 15625 = 976,593,750` cross strictly below `(1/2) * N^(9/4)`, certified in exact
integers by `(2 * (4 * 15625^2 + 2 * 15625))^4 < 15625^9`, holding for every integer `N ≥ 4,098`
(sharp at `N = 4,097`). -/
theorem continued_product_r1_refresh0_below_half_n225_d6 :
    continuedUpdateNoRefreshMuls 15625 1 1 = 976593750 ∧
    (2 * (4 * 15625 ^ 2 + 2 * 15625)) ^ 4 < 15625 ^ 9 ∧
    4097 ^ 9 ≤ (2 * (4 * 4097 ^ 2 + 2 * 4097)) ^ 4 ∧
    (2 * (4 * 4098 ^ 2 + 2 * 4098)) ^ 4 < 4098 ^ 9 ∧
    ∀ N ≥ 4098, (2 * continuedUpdateNoRefreshMuls N 1 1) ^ 4 < N ^ 9 := by
  refine ⟨by norm_num [continuedUpdateNoRefreshMuls], by norm_num, by norm_num, by norm_num, ?_⟩
  intro N hN
  have hN4_pos : 0 < N ^ 4 := Nat.pow_pos (by omega : 0 < N)
  have hfac_lhs : (2 * continuedUpdateNoRefreshMuls N 1 1) ^ 4 = (8 * N + 4) ^ 4 * N ^ 4 := by
    unfold continuedUpdateNoRefreshMuls
    ring
  have hfac_rhs : N ^ 9 = N ^ 5 * N ^ 4 := by ring
  rw [hfac_lhs, hfac_rhs]
  apply Nat.mul_lt_mul_of_pos_right _ hN4_pos
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
  have hgap : (k + 4098) ^ 5 =
      (8 * (k + 4098) + 4) ^ 4 +
      (k ^ 5 + 16394 * k ^ 4 + 100786216 * k ^ 3 + 275381561424 * k ^ 2 +
        282162926852176 * k + 172092460832) := by
    ring
  omega

private theorem div_lt_tile_count {x q K : ℕ} (_hK : 0 < K) (hx : x < q * K) : x / K < q := by
  by_contra hge
  have hq : q ≤ x / K := Nat.le_of_not_lt hge
  have hmul : q * K ≤ (x / K) * K := Nat.mul_le_mul_right K hq
  have hle : (x / K) * K ≤ x := Nat.div_mul_le_self x K
  omega

private theorem div_mul_add_mod_eq (x K : ℕ) : (x / K) * K + x % K = x := by
  have h := Nat.div_add_mod x K
  linarith

private theorem tile_flat_lt {b q u K : ℕ} (hb : b < q) (hu : u < K) : b * K + u < q * K := by
  have h1 : b + 1 ≤ q := hb
  calc b * K + u < b * K + K := Nat.add_lt_add_left hu (b * K)
    _ = (b + 1) * K := by ring
    _ ≤ q * K := Nat.mul_le_mul_right K h1

private theorem euclid_pair_unique {b₁ u₁ b₂ u₂ K : ℕ}
    (hu₁ : u₁ < K) (hu₂ : u₂ < K) (heq : b₁ * K + u₁ = b₂ * K + u₂) :
    b₁ = b₂ ∧ u₁ = u₂ := by
  have hb : b₁ = b₂ := by
    by_contra hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hle : (b₁ + 1) * K ≤ b₂ * K := Nat.mul_le_mul_right K hlt
      have hexp : (b₁ + 1) * K = b₁ * K + K := by ring
      omega
    · have hle : (b₂ + 1) * K ≤ b₁ * K := Nat.mul_le_mul_right K hgt
      have hexp : (b₂ + 1) * K = b₂ * K + K := by ring
      omega
  subst hb
  exact ⟨rfl, by omega⟩

private def tileFlatEquiv (q K : ℕ) (hK : 0 < K) : Fin q × Fin K ≃ Fin (q * K) where
  toFun tw := ⟨tw.1.val * K + tw.2.val, tile_flat_lt tw.1.isLt tw.2.isLt⟩
  invFun idx := (⟨idx.val / K, div_lt_tile_count hK idx.isLt⟩, ⟨idx.val % K, Nat.mod_lt idx.val hK⟩)
  left_inv := by
    rintro ⟨b, u⟩
    have hpair := euclid_pair_unique (Nat.mod_lt (b.val * K + u.val) hK) u.isLt
      (div_mul_add_mod_eq (b.val * K + u.val) K)
    exact Prod.ext (Fin.ext hpair.1) (Fin.ext hpair.2)
  right_inv := fun idx => Fin.ext (div_mul_add_mod_eq idx.val K)

/-- Outer tile index `⌊i / K⌋ : Fin q_r` of global index `i : Fin r` when `r ≤ q_r * K` and `0 < K`. -/
def tileIdx {r q_r K : ℕ} (_hK : 0 < K) (hr : r ≤ q_r * K) (i : Fin r) : Fin q_r :=
  ⟨i.val / K, by
    have hx : i.val < q_r * K := Nat.lt_of_lt_of_le i.isLt hr
    by_contra hge
    have hq : q_r ≤ i.val / K := Nat.le_of_not_lt hge
    have hmul : q_r * K ≤ (i.val / K) * K := Nat.mul_le_mul_right K hq
    have hle : (i.val / K) * K ≤ i.val := Nat.div_mul_le_self i.val K
    omega⟩

/-- Intra-tile local offset `i % K : Fin K` of global index `i : Fin r` when `0 < K`. -/
def tileLocal {r K : ℕ} (hK : 0 < K) (i : Fin r) : Fin K :=
  ⟨i.val % K, Nat.mod_lt i.val hK⟩

/-- Extract the `(b_r, b_c)` `K × K` sub-tile from an ambient `(q_r * K) × (q_c * K)` matrix. -/
def extractSubTile {R : Type*} {q_r q_c : ℕ} (K : ℕ)
    (M_pad : Matrix (Fin (q_r * K)) (Fin (q_c * K)) R)
    (b_r : Fin q_r) (b_c : Fin q_c) : Matrix (Fin K) (Fin K) R :=
  Matrix.of fun u v =>
    M_pad ⟨b_r.val * K + u.val, by
            have h1 : b_r.val + 1 ≤ q_r := b_r.isLt
            calc b_r.val * K + u.val < b_r.val * K + K := Nat.add_lt_add_left u.isLt (b_r.val * K)
              _ = (b_r.val + 1) * K := by ring
              _ ≤ q_r * K := Nat.mul_le_mul_right K h1⟩
          ⟨b_c.val * K + v.val, by
            have h1 : b_c.val + 1 ≤ q_c := b_c.isLt
            calc b_c.val * K + v.val < b_c.val * K + K := Nat.add_lt_add_left v.isLt (b_c.val * K)
              _ = (b_c.val + 1) * K := by ring
              _ ≤ q_c * K := Nat.mul_le_mul_right K h1⟩

/-- **Block-Tiled Matrix Multiplication Extraction Under Arbitrary Padded-Column Completion of `A`
(`blockTiled_arbitraryColCompletion_matmul_extract_exact`):**
Over every `Semiring R`, if `A_pad : Matrix (Fin (qm * K)) (Fin (qn * K)) R` agrees with `A` on the
top-left `m × n` active domain (`A_pad i k = A i k` for `i < m, k < n`) while carrying **completely
arbitrary** entries across all padded columns `k ≥ n` and padded rows `i ≥ m` (for instance, an
incidence-preserving completion on radix-5 tiles), and `B_pad` is zero-padded outside `n × p`, then
for every `0 < K` with `m ≤ qm * K`, `n ≤ qn * K`, `p ≤ qp * K`, summing the `qn` `K × K` tile
products at tile `(⌊i / K⌋, ⌊j / K⌋)` and local offset `(i % K, j % K)` recovers `(A * B) i j`
identically. -/
theorem blockTiled_arbitraryColCompletion_matmul_extract_exact {R : Type*} [Semiring R]
    {m n p K qm qn qp : ℕ} (hK : 0 < K)
    (hm : m ≤ qm * K) (hn : n ≤ qn * K) (hp : p ≤ qp * K)
    (A : Matrix (Fin m) (Fin n) R) (B : Matrix (Fin n) (Fin p) R)
    (A_pad : Matrix (Fin (qm * K)) (Fin (qn * K)) R)
    (B_pad : Matrix (Fin (qn * K)) (Fin (qp * K)) R)
    (hA : ∀ (i : Fin m) (k : Fin n) (hi : i.1 < qm * K) (hk : k.1 < qn * K),
      A_pad ⟨i.1, hi⟩ ⟨k.1, hk⟩ = A i k)
    (hB : ∀ (k : Fin (qn * K)) (j : Fin (qp * K)),
      B_pad k j = if h : k.1 < n ∧ j.1 < p then B ⟨k.1, h.1⟩ ⟨j.1, h.2⟩ else 0)
    (i : Fin m) (j : Fin p) :
    (∑ t : Fin qn,
      extractSubTile K A_pad (tileIdx hK hm i) t *
        extractSubTile K B_pad t (tileIdx hK hp j))
      (tileLocal hK i) (tileLocal hK j) = (A * B) i j := by
  have hi_eq : (tileIdx hK hm i).val * K + (tileLocal hK i).val = i.val :=
    div_mul_add_mod_eq i.val K
  have hj_eq : (tileIdx hK hp j).val * K + (tileLocal hK j).val = j.val :=
    div_mul_add_mod_eq j.val K
  let iPad : Fin (qm * K) := ⟨i.val, Nat.lt_of_lt_of_le i.isLt hm⟩
  let jPad : Fin (qp * K) := ⟨j.val, Nat.lt_of_lt_of_le j.isLt hp⟩
  have hsum_apply :
      (∑ t : Fin qn,
        extractSubTile K A_pad (tileIdx hK hm i) t *
          extractSubTile K B_pad t (tileIdx hK hp j))
        (tileLocal hK i) (tileLocal hK j) =
      ∑ t : Fin qn, ∑ w : Fin K,
        extractSubTile K A_pad (tileIdx hK hm i) t (tileLocal hK i) w *
          extractSubTile K B_pad t (tileIdx hK hp j) w (tileLocal hK j) := by
    simp only [Matrix.sum_apply, Matrix.mul_apply]
  rw [hsum_apply, ← Fintype.sum_prod_type']
  have hterm : ∀ tw : Fin qn × Fin K,
      extractSubTile K A_pad (tileIdx hK hm i) tw.1 (tileLocal hK i) tw.2 *
        extractSubTile K B_pad tw.1 (tileIdx hK hp j) tw.2 (tileLocal hK j) =
      A_pad iPad (tileFlatEquiv qn K hK tw) * B_pad (tileFlatEquiv qn K hK tw) jPad := by
    rintro ⟨t, w⟩
    dsimp [extractSubTile, tileFlatEquiv]
    have hi_fin :
        (⟨(tileIdx hK hm i).val * K + (tileLocal hK i).val,
          tile_flat_lt (tileIdx hK hm i).isLt (tileLocal hK i).isLt⟩ : Fin (qm * K)) = iPad :=
      Fin.ext hi_eq
    have hj_fin :
        (⟨(tileIdx hK hp j).val * K + (tileLocal hK j).val,
          tile_flat_lt (tileIdx hK hp j).isLt (tileLocal hK j).isLt⟩ :
            Fin (qp * K)) = jPad :=
      Fin.ext hj_eq
    rw [hi_fin, hj_fin]
  simp_rw [hterm]
  rw [Equiv.sum_comp (tileFlatEquiv qn K hK)
    (fun idx : Fin (qn * K) => A_pad iPad idx * B_pad idx jPad)]
  let S : Finset (Fin (qn * K)) := (Finset.univ : Finset (Fin (qn * K))).filter (fun k => k.val < n)
  have hfilter :
      (∑ idx : Fin (qn * K), A_pad iPad idx * B_pad idx jPad) =
        ∑ idx ∈ S, A_pad iPad idx * B_pad idx jPad := by
    symm
    apply Finset.sum_subset (Finset.subset_univ S)
    intro idx _ hnot
    have hkn : ¬ (idx.val < n) :=
      fun hlt => hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ idx, hlt⟩)
    have hcond : ¬ (idx.1 < n ∧ jPad.1 < p) := fun h => hkn h.1
    rw [hB idx jPad, dif_neg hcond, mul_zero]
  rw [hfilter, Matrix.mul_apply]
  symm
  apply Finset.sum_bij (fun (k : Fin n) _ => (⟨k.val, Nat.lt_of_lt_of_le k.isLt hn⟩ : Fin (qn * K)))
  · intro k _
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, k.isLt⟩
  · intro k₁ _ k₂ _ heq
    exact Fin.ext (congrArg (Fin.val : Fin (qn * K) → ℕ) heq)
  · intro idx hidx
    have hlt : idx.val < n := (Finset.mem_filter.mp hidx).2
    exact ⟨⟨idx.val, hlt⟩, Finset.mem_univ _, Fin.ext rfl⟩
  · intro k _
    have hA_eq : A_pad iPad ⟨k.val, Nat.lt_of_lt_of_le k.isLt hn⟩ = A i k :=
      hA i k (Nat.lt_of_lt_of_le i.isLt hm) (Nat.lt_of_lt_of_le k.isLt hn)
    have hcond : k.val < n ∧ jPad.1 < p := ⟨k.isLt, j.isLt⟩
    have hB_eq : B_pad ⟨k.val, Nat.lt_of_lt_of_le k.isLt hn⟩ jPad = B k j := by
      rw [hB]
      change (if h : k.val < n ∧ jPad.1 < p then B ⟨k.val, h.1⟩ ⟨j.val, h.2⟩ else 0) = B k j
      rw [dif_pos hcond]
    rw [hA_eq, hB_eq]

/-- **Refreshed-Factor Two-Sided Continued Product Identity (`refreshed_factor_continued_product_exact`):**
Over every `CommRing R`, forming the refreshed left factor `A' = A0 + U * V^T` first and contracting
`(A' * S) * T^T` directly eliminates the `2 * r * s * N` cross-term multiplications (`V^T * S` and
`U * (V^T * S)`), computing `(A0 + U * V^T) * (B0 + S * T^T)` in `3 * (r + s) * N^2` total
multiplications including in-place base refresh. -/
theorem refreshed_factor_continued_product_exact {R : Type*} [CommRing R]
    {m k n r s : Type*} [Fintype k] [Fintype r] [Fintype s]
    (A0 : Matrix m k R) (U : Matrix m r R) (V : Matrix k r R)
    (B0 : Matrix k n R) (S : Matrix k s R) (T : Matrix n s R) :
    let Z := V.transpose * B0
    let A' := A0 + U * V.transpose
    A0 * B0 + U * Z + (A' * S) * T.transpose =
      (A0 + U * V.transpose) * (B0 + S * T.transpose) := by
  dsimp only
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc]

/-- Setup-inclusive total multiplications `N^3 + 3 * N^2 * ∑_{q=1}^Q (r_q + s_q)` across `Q`
variable-rank refreshed-factor continued updates (`refreshed_factor_continued_product_exact`). -/
def refreshedFactorTotalMuls (N sumCombinedRanks : ℕ) : ℕ :=
  N ^ 3 + 3 * N ^ 2 * sumCombinedRanks

private theorem jensen_pow4_8_27_nat (A B : ℕ) :
    (8 * A + 27 * B) ^ 4 ≤ 35 ^ 3 * (8 * A ^ 4 + 27 * B ^ 4) := by
  rcases le_total A B with hAB | hBA
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hAB
    have hid :
        35 ^ 3 * (8 * A ^ 4 + 27 * (A + d) ^ 4) =
          (8 * A + 27 * (A + d)) ^ 4 +
            216 * d ^ 2 * (1569 * A ^ 2 + 2882 * A * (A + d) + 2899 * (A + d) ^ 2) := by
      ring
    omega
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hBA
    have hid :
        35 ^ 3 * (8 * (B + d) ^ 4 + 27 * B ^ 4) =
          (8 * (B + d) + 27 * B) ^ 4 +
            216 * d ^ 2 * (1569 * (B + d) ^ 2 + 2882 * (B + d) * B + 2899 * B ^ 2) := by
      ring
    omega

/-- **Exact Quarter-Power Mean-Rank Ceiling (`r̄ + s̄ ≤ N^(1/4) / 8`, `Q ≥ 9 N^(3/4)`) for
Setup-Inclusive Sub-`(1/2) N^2.25` Refreshed-Factor Continued Updates
(`refreshed_factor_quarter_power_rank_below_half_n225`):**
Across any `Q` continued updates of arbitrary variable ranks `(r_q, s_q)` with cumulative rank sum
`sumCombinedRanks = ∑_{q=1}^Q (r_q + s_q)`, whenever `1 ≤ N`, `9^4 * N^3 ≤ Q^4` (`Q ≥ 9 N^(3/4)`),
and `(8 * sumCombinedRanks)^4 ≤ Q^4 * N` (average combined rank `sumCombinedRanks / Q ≤ N^(1/4) / 8`,
attaining the exact `Θ(N^(1/4))` information-theoretic rank exponent), setup-inclusive total
multiplications `refreshedFactorTotalMuls N sumCombinedRanks` lie strictly below `(1/2) * Q * N^(9/4)`:
`(2 * refreshedFactorTotalMuls N sumCombinedRanks)^4 < Q^4 * N^9`. -/
theorem refreshed_factor_quarter_power_rank_below_half_n225
    (N Q sumCombinedRanks : ℕ)
    (hN : 1 ≤ N)
    (hQ : 9 ^ 4 * N ^ 3 ≤ Q ^ 4)
    (hRank : (8 * sumCombinedRanks) ^ 4 ≤ Q ^ 4 * N) :
    (2 * refreshedFactorTotalMuls N sumCombinedRanks) ^ 4 < Q ^ 4 * N ^ 9 := by
  let A : ℕ := 9 * N ^ 3
  let B : ℕ := 8 * N ^ 2 * sumCombinedRanks
  have h36 : 36 * (2 * refreshedFactorTotalMuls N sumCombinedRanks) = 8 * A + 27 * B := by
    unfold refreshedFactorTotalMuls
    dsimp [A, B]
    ring
  have hA4 : A ^ 4 ≤ Q ^ 4 * N ^ 9 := by
    calc A ^ 4 = (9 ^ 4 * N ^ 3) * N ^ 9 := by dsimp [A]; ring
      _ ≤ Q ^ 4 * N ^ 9 := Nat.mul_le_mul_right (N ^ 9) hQ
  have hB4 : B ^ 4 ≤ Q ^ 4 * N ^ 9 := by
    calc B ^ 4 = (8 * sumCombinedRanks) ^ 4 * N ^ 8 := by dsimp [B]; ring
      _ ≤ (Q ^ 4 * N) * N ^ 8 := Nat.mul_le_mul_right (N ^ 8) hRank
      _ = Q ^ 4 * N ^ 9 := by ring
  have hN3_pos : 1 ≤ N ^ 3 := Nat.one_le_pow 3 N hN
  have hN9_pos : 0 < N ^ 9 := Nat.pow_pos (Nat.lt_of_lt_of_le Nat.zero_lt_one hN)
  have hQ4_pos : 0 < Q ^ 4 := by
    have h9 : 0 < 9 ^ 4 * N ^ 3 := Nat.mul_pos (by norm_num) (Nat.lt_of_lt_of_le Nat.zero_lt_one hN3_pos)
    exact lt_of_lt_of_le h9 hQ
  have hQN_pos : 0 < Q ^ 4 * N ^ 9 := Nat.mul_pos hQ4_pos hN9_pos
  have hscaled :
      36 ^ 4 * (2 * refreshedFactorTotalMuls N sumCombinedRanks) ^ 4 <
        36 ^ 4 * (Q ^ 4 * N ^ 9) := by
    calc 36 ^ 4 * (2 * refreshedFactorTotalMuls N sumCombinedRanks) ^ 4
        = (36 * (2 * refreshedFactorTotalMuls N sumCombinedRanks)) ^ 4 := by ring
      _ = (8 * A + 27 * B) ^ 4 := by rw [h36]
      _ ≤ 35 ^ 3 * (8 * A ^ 4 + 27 * B ^ 4) := jensen_pow4_8_27_nat A B
      _ ≤ 35 ^ 3 * (8 * (Q ^ 4 * N ^ 9) + 27 * (Q ^ 4 * N ^ 9)) :=
          Nat.mul_le_mul_left (35 ^ 3)
            (Nat.add_le_add (Nat.mul_le_mul_left 8 hA4) (Nat.mul_le_mul_left 27 hB4))
      _ = 35 ^ 4 * (Q ^ 4 * N ^ 9) := by ring
      _ < 36 ^ 4 * (Q ^ 4 * N ^ 9) :=
          Nat.mul_lt_mul_of_pos_right (by norm_num : 35 ^ 4 < 36 ^ 4) hQN_pos
  exact Nat.lt_of_mul_lt_mul_left hscaled

/-! ## Part 9: Canonical Projective-Prefix Radix-5 Transform Recurrence, Residue Lookup & Total-Operation Crossings -/

/-- Per-vector intermediate addition recurrence for the canonical projective-prefix radix-5
hyperplane transform across `s` completed prefix stages (`4` additions for the global sum plus
`100` additions per prior projective direction `(5^s - 1) / 4`, i.e., `25 * (5^s - 1)`). -/
def projectivePrefixIntermediate : ℕ → ℕ
  | 0 => 0
  | s + 1 => 5 * projectivePrefixIntermediate s + 4 + 25 * (5 ^ s - 1)

/-- Per-vector forward addition count of the canonical projective-prefix radix-5 transform at
dimension `d = s + 1` (`N = 5^(s + 1)`), where the final stage drops residue `0` on projective
directions (`80` additions per prior projective direction `(5^s - 1) / 4`, i.e., `20 * (5^s - 1)`). -/
def projectivePrefixForward (s : ℕ) : ℕ :=
  5 * projectivePrefixIntermediate s + 4 + 20 * (5 ^ s - 1)

/-- Five-entry modular inverse lookup table in `(ℤ/5ℤ)ˣ` used by the C11 canonical
projective-prefix radix-5 panel kernel. -/
def projectivePrefixInv5 (c : Fin 5) : ℕ :=
  match c.val with
  | 2 => 3
  | 3 => 2
  | 4 => 4
  | _ => 1

/-- Exact total scalar operation count `N * (projectivePrefixForward s + 7 * N)` at dimension
`d = s + 1` (`N = 5^(s + 1)`) for an `N × N` four-tap incidence product (`4` tap multiplications
plus `3` tap additions per output cell, plus `N` columns of `projectivePrefixForward s` additions). -/
def projectivePrefixFourTapOps (s : ℕ) : ℕ :=
  5 ^ (s + 1) * (projectivePrefixForward s + 7 * 5 ^ (s + 1))

/-- **Closed-Form Intermediate Addition Identity of the Canonical Projective-Prefix Radix-5
Transform (`projectivePrefix_intermediate_formula`):**
For every prefix stage `s : ℕ`, `4 * projectivePrefixIntermediate s + 21 * 5^s = 20 * s * 5^s + 21`. -/
theorem projectivePrefix_intermediate_formula (s : ℕ) :
    4 * projectivePrefixIntermediate s + 21 * 5 ^ s = 20 * s * 5 ^ s + 21 := by
  induction s with
  | zero => decide
  | succ s ih =>
    rw [projectivePrefixIntermediate, Nat.pow_succ]
    have hp : 1 ≤ 5 ^ s := Nat.one_le_pow s 5 (by decide)
    have hrhs : 20 * (s + 1) * (5 ^ s * 5) = 5 * (20 * s * 5 ^ s) + 100 * 5 ^ s := by ring
    rw [hrhs]
    omega

/-- **Closed-Form Forward Addition Identity of the Canonical Projective-Prefix Radix-5 Transform
(`projectivePrefix_forward_formula`):**
At dimension `d = s + 1` (`N = 5^(s + 1)`),
`4 * projectivePrefixForward s + 25 * 5^(s + 1) = 20 * (s + 1) * 5^(s + 1) + 41`, yielding
`((20 * d - 25) * 5^d + 41) / 4` per-column additions for every `d ≥ 1` (`s = d - 1`). -/
theorem projectivePrefix_forward_formula (s : ℕ) :
    4 * projectivePrefixForward s + 25 * 5 ^ (s + 1) = 20 * (s + 1) * 5 ^ (s + 1) + 41 := by
  rw [projectivePrefixForward, Nat.pow_succ]
  have hi := projectivePrefix_intermediate_formula s
  have hp : 1 ≤ 5 ^ s := Nat.one_le_pow s 5 (by decide)
  have hrhs : 20 * (s + 1) * (5 ^ s * 5) = 5 * (20 * s * 5 ^ s) + 100 * 5 ^ s := by ring
  rw [hrhs]
  omega

/-- **Concrete Per-Column and `N = 15,625` (`d = 6`) 4-Tap Scalar Operation Counts of the
Canonical Projective-Prefix Radix-5 Transform (`projectivePrefix_concrete_counts`):**
Certifies per-column additions `4, 104, 1104, 8604, 58604, 371104` across `d = 1 .. 6`
(`3.37×` fewer transform additions than `1,250,104` at `d = 6`) and total 4-tap `N × N` scalar
operations `7,507,484,375` at `d = 6, N = 15,625`. -/
theorem projectivePrefix_concrete_counts :
    projectivePrefixForward 0 = 4 ∧
    projectivePrefixForward 1 = 104 ∧
    projectivePrefixForward 2 = 1104 ∧
    projectivePrefixForward 3 = 8604 ∧
    projectivePrefixForward 4 = 58604 ∧
    projectivePrefixForward 5 = 371104 ∧
    15625 * (projectivePrefixForward 5 + 7 * 15625) = 7507484375 := by
  decide

/-- **Exactness of the Five-Entry Modular-Inverse Residue Lookup (`projectivePrefix_residue_lookup_exact`):**
For every nonzero scalar `c ∈ (ℤ/5ℤ)ˣ` (`c.val ≠ 0`) and residues `r, t, a ∈ Fin 5`,
`(c * a + r) % 5 = t` holds if and only if `a = (inv5(c) * (t + 5 - r)) % 5`. -/
theorem projectivePrefix_residue_lookup_exact :
    ∀ c r t a : Fin 5, c.val ≠ 0 →
      ((c.val * a.val + r.val) % 5 = t.val ↔
        a.val = (projectivePrefixInv5 c * (t.val + 5 - r.val)) % 5) := by
  intro c r
  fin_cases c <;> fin_cases r <;> decide

/-- **Sharp Total Scalar-Operation Sub-`N^(9/4)` (`d = 10`) and Sub-`(1/2) N^(9/4)` (`d = 12`)
Crossings Under Canonical Projective-Prefix Radix-5 Pruning (`projectivePrefix_fourTap_crossings`):**
Including all transform additions, tap multiplications, and tap additions, 4-tap `N × N` incidence
multiplication crosses strictly below `N^(9/4)` at `d = 10` (`s = 9`, sharp vs `d = 9`) and
strictly below `(1/2) * N^(9/4)` at `d = 12` (`s = 11`, sharp vs `d = 11`). -/
theorem projectivePrefix_fourTap_crossings :
    (5 ^ 9) ^ 9 ≤ (projectivePrefixFourTapOps 8) ^ 4 ∧
    (projectivePrefixFourTapOps 9) ^ 4 < (5 ^ 10) ^ 9 ∧
    (5 ^ 11) ^ 9 ≤ (2 * projectivePrefixFourTapOps 10) ^ 4 ∧
    (2 * projectivePrefixFourTapOps 11) ^ 4 < (5 ^ 12) ^ 9 := by
  decide

/-! ## Part 10: Counted Uniform `[AddCommGroup R]` and `[CommRing R]` Circuits Executing the
Canonical Projective-Prefix Radix-5 Transform, Four-Term Incidence Products, and Generic-Base Updates -/

open PaperProofs.HyperplaneIncidence

private theorem card_vec5_local (d : ℕ) : Fintype.card (Vec5 d) = 5 ^ d := by
  rw [Fintype.card_fun, ZMod.card 5, Fintype.card_fin]

private theorem card_units5_local : Fintype.card (ZMod 5)ˣ = 4 := by decide

private theorem card_nonzero5_local : Fintype.card {t : ZMod 5 // t ≠ 0} = 4 := by decide

private def fin5EquivZMod5 : Fin 5 ≃ ZMod 5 where
  toFun r := (r.val : ZMod 5)
  invFun a := ⟨a.val, a.val_lt⟩
  left_inv r := by
    ext
    simp [ZMod.val_natCast, Nat.mod_eq_of_lt r.isLt]
  right_inv a := ZMod.natCast_zmod_val a

private def snocEquiv5 (r : ℕ) : (ZMod 5 × Vec5 r) ≃ Vec5 (r + 1) where
  toFun ay := Fin.snoc ay.2 ay.1
  invFun x := (x (Fin.last r), Fin.init x)
  left_inv := by
    rintro ⟨a, y⟩
    apply Prod.ext
    · simp [Fin.snoc]
    · funext i
      simp [Fin.init, Fin.snoc]
  right_inv x := by
    funext i
    refine Fin.lastCases ?_ ?_ i
    · simp [Fin.snoc]
    · intro j
      simp [Fin.init, Fin.snoc]

private theorem dot5_snoc {r : ℕ} (q y : Vec5 r) (b a : ZMod 5) :
    dot5 (Fin.snoc q b) (Fin.snoc y a) = dot5 q y + b * a := by
  unfold dot5
  rw [Fin.sum_univ_castSucc]
  simp [Fin.snoc]

private theorem totalSum_snoc {R : Type*} [AddCommMonoid R] {r : ℕ} (f : Vec5 (r + 1) → R) :
    totalSum f = ∑ a : ZMod 5, totalSum (fun y : Vec5 r => f (Fin.snoc y a)) := by
  unfold totalSum
  rw [← Equiv.sum_comp (snocEquiv5 r) f, Fintype.sum_prod_type]
  rfl

private theorem sliceSum_snoc_eq {R : Type*} [AddCommMonoid R] {r : ℕ}
    (f : Vec5 (r + 1) → R) (q : Vec5 r) (b t : ZMod 5) :
    sliceSum f (Fin.snoc q b) t =
      ∑ a : ZMod 5,
        ∑ y ∈ Finset.univ.filter (fun y : Vec5 r => dot5 q y + b * a = t),
          f (Fin.snoc y a) := by
  unfold sliceSum
  simp_rw [Finset.sum_filter]
  rw [← Equiv.sum_comp (snocEquiv5 r), Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro y _
  simp only [snocEquiv5, Equiv.coe_fn_mk, dot5_snoc]

private theorem sliceSum_snoc_zero_top {R : Type*} [AddCommMonoid R] {r : ℕ}
    (f : Vec5 (r + 1) → R) (q : Vec5 r) (t : ZMod 5) :
    sliceSum f (Fin.snoc q 0) t =
      ∑ a : ZMod 5, sliceSum (fun y : Vec5 r => f (Fin.snoc y a)) q t := by
  rw [sliceSum_snoc_eq]
  apply Finset.sum_congr rfl
  intro a _
  simp [sliceSum]

private theorem sliceSum_snoc_zero_init {R : Type*} [AddCommMonoid R] {r : ℕ}
    (f : Vec5 (r + 1) → R) (t : ZMod 5) :
    sliceSum f (Fin.snoc 0 1) t = totalSum (fun y : Vec5 r => f (Fin.snoc y t)) := by
  rw [sliceSum_snoc_eq]
  rw [Finset.sum_eq_single t]
  · simp [totalSum]
  · intro a _ hat
    have hempty :
        Finset.univ.filter (fun y : Vec5 r => dot5 (0 : Vec5 r) y + (1 : ZMod 5) * a = t) = ∅ := by
      ext y
      simp [hat]
    rw [hempty, Finset.sum_empty]
  · intro hnot
    exact False.elim (hnot (Finset.mem_univ t))

private theorem sliceSum_snoc_unitScale {R : Type*} [AddCommMonoid R] {r : ℕ}
    (f : Vec5 (r + 1) → R) (c : (ZMod 5)ˣ) (q : Vec5 r) (t : ZMod 5) :
    sliceSum f (Fin.snoc (unitScale c q) 1) t =
      ∑ a : ZMod 5,
        sliceSum (fun y : Vec5 r => f (Fin.snoc y a)) q
          (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t - a)) := by
  rw [sliceSum_snoc_eq]
  apply Finset.sum_congr rfl
  intro a _
  unfold sliceSum
  congr 1
  ext y
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, dot5_unitScale_left, one_mul]
  constructor
  · intro h
    have h1 : c.val * dot5 q y = t - a := eq_sub_iff_add_eq.mpr h
    calc dot5 q y = 1 * dot5 q y := (one_mul _).symm
      _ = (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * c.val) * dot5 q y := by rw [Units.inv_mul]
      _ = ((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (c.val * dot5 q y) := mul_assoc _ _ _
      _ = ((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t - a) := by rw [h1]
  · intro h
    rw [h, ← mul_assoc, Units.mul_inv, one_mul, sub_add_cancel]

private theorem init_mem_canonDirs_of_last_zero {r : ℕ} {p : Vec5 (r + 1)}
    (hp : p ∈ canonDirs (r + 1)) (h0 : p (Fin.last r) = 0) :
    Fin.init p ∈ canonDirs r := by
  obtain ⟨m, hm1, hgt⟩ := mem_canonDirs.mp hp
  have hmlt : m < Fin.last r := by
    refine lt_of_le_of_ne (Fin.le_last m) ?_
    intro heq
    rw [heq, h0] at hm1
    exact one_ne_zero hm1.symm
  rw [mem_canonDirs]
  refine ⟨⟨m.val, hmlt⟩, ?_, ?_⟩
  · simpa [Fin.init] using hm1
  · intro j hj
    have hmj : m < j.castSucc := hj
    simpa [Fin.init] using hgt j.castSucc hmj

private abbrev InterWire (r : ℕ) :=
  Unit ⊕ ({q : Vec5 r // q ∈ canonDirs r} × ZMod 5)

private abbrev ForwardWire (s : ℕ) :=
  Unit ⊕ ({p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)} × {t : ZMod 5 // t ≠ 0})

private noncomputable def routeInterStage (r : ℕ) :
    InterWire (r + 1) →
      ZMod 5 ⊕ (Unit ⊕ ({q : Vec5 r // q ∈ canonDirs r} × Option (ZMod 5)ˣ × ZMod 5))
  | .inl () => .inr (.inl ())
  | .inr (p, t) =>
    if h0 : p.1 (Fin.last r) = 0 then
      .inr (.inr (⟨Fin.init p.1, init_mem_canonDirs_of_last_zero p.2 h0⟩, none, t))
    else if hinit : Fin.init p.1 = 0 then
      .inl t
    else
      let hc := Classical.choose_spec (exists_unit_canonDir_of_ne_zero hinit)
      let c := Classical.choose (exists_unit_canonDir_of_ne_zero hinit)
      let q := Classical.choose hc
      let hq := (Classical.choose_spec hc).1
      .inr (.inr (⟨q, hq⟩, some c, t))

private noncomputable def projPrefixInterCircuit :
    (r : ℕ) → AddCircuit (Vec5 r) (InterWire r)
  | 0 => AddCircuit.copyLayer (fun _ => (0 : Vec5 0))
  | r + 1 =>
    let splitIn : AddCircuit (Vec5 (r + 1)) (ZMod 5 × Vec5 r) :=
      AddCircuit.copyLayer (fun ay => Fin.snoc ay.2 ay.1)
    let childPar := (projPrefixInterCircuit r).mapOuter (ZMod 5)
    let sumStep := AddCircuit.copyAndFinSumCircuit 4
      (C_out := ZMod 5)
      (S_out := Unit ⊕ ({q : Vec5 r // q ∈ canonDirs r} × Option (ZMod 5)ˣ × ZMod 5))
      (fun t => (t, Sum.inl ()))
      (fun s idx =>
        match s with
        | .inl () => (fin5EquivZMod5 idx, .inl ())
        | .inr (q, none, t) => (fin5EquivZMod5 idx, .inr (q, t))
        | .inr (q, some c, t) =>
          (fin5EquivZMod5 idx, .inr (q, (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t - fin5EquivZMod5 idx)))))
    let routeOut := AddCircuit.copyLayer (routeInterStage r)
    ((splitIn.comp childPar).comp sumStep).comp routeOut

private theorem eval_projPrefixInterCircuit {R : Type*} [AddCommGroup R] :
    ∀ (r : ℕ) (f : Vec5 r → R),
      (projPrefixInterCircuit r).eval f (.inl ()) = totalSum f ∧
      ∀ (p : {q : Vec5 r // q ∈ canonDirs r}) (t : ZMod 5),
        (projPrefixInterCircuit r).eval f (.inr (p, t)) = sliceSum f p.1 t
  | 0, f => by
    refine ⟨?_, ?_⟩
    · simp only [projPrefixInterCircuit, AddCircuit.eval_copyLayer, totalSum]
      have huniv : (Finset.univ : Finset (Vec5 0)) = {0} := by
        ext x
        simp only [Finset.mem_univ, Finset.mem_singleton, true_iff]
        exact Subsingleton.elim x 0
      rw [huniv, Finset.sum_singleton]
    · intro p
      obtain ⟨m, _⟩ := mem_canonDirs.mp p.2
      exact Fin.elim0 m
  | r + 1, f => by
    have ih := fun (a : ZMod 5) =>
      eval_projPrefixInterCircuit r (fun y : Vec5 r => f (Fin.snoc y a))
    let childEnv : ZMod 5 × InterWire r → R :=
      ((projPrefixInterCircuit r).mapOuter (ZMod 5)).eval
        (fun ay : ZMod 5 × Vec5 r => f (Fin.snoc ay.2 ay.1))
    have hchild_tot : ∀ a : ZMod 5, childEnv (a, .inl ()) =
        totalSum (fun y : Vec5 r => f (Fin.snoc y a)) := by
      intro a
      simpa [childEnv, AddCircuit.eval_mapOuter] using (ih a).1
    have hchild_slice : ∀ (a : ZMod 5) (q : {q : Vec5 r // q ∈ canonDirs r}) (s : ZMod 5),
        childEnv (a, .inr (q, s)) = sliceSum (fun y : Vec5 r => f (Fin.snoc y a)) q.1 s := by
      intro a q s
      simpa [childEnv, AddCircuit.eval_mapOuter] using (ih a).2 q s
    have hsum := AddCircuit.eval_copyAndFinSumCircuit 4
      (C_out := ZMod 5)
      (S_out := Unit ⊕ ({q : Vec5 r // q ∈ canonDirs r} × Option (ZMod 5)ˣ × ZMod 5))
      (fun t => (t, Sum.inl ()))
      (fun s idx =>
        match s with
        | .inl () => (fin5EquivZMod5 idx, .inl ())
        | .inr (q, none, t) => (fin5EquivZMod5 idx, .inr (q, t))
        | .inr (q, some c, t) =>
          (fin5EquivZMod5 idx, .inr (q, (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t - fin5EquivZMod5 idx)))))
      childEnv
    refine ⟨?_, ?_⟩
    · simp only [projPrefixInterCircuit, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
      change _ = totalSum f
      dsimp only [routeInterStage]
      rw [hsum.2 (.inl ())]
      simp only [hchild_tot]
      rw [Equiv.sum_comp fin5EquivZMod5 (fun a : ZMod 5 => totalSum (fun y => f (Fin.snoc y a)))]
      exact (totalSum_snoc f).symm
    · intro p t
      simp only [projPrefixInterCircuit, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
      dsimp only [routeInterStage]
      by_cases h0 : p.1 (Fin.last r) = 0
      · rw [dif_pos h0, hsum.2 (.inr (⟨Fin.init p.1, init_mem_canonDirs_of_last_zero p.2 h0⟩, none, t))]
        simp only [hchild_slice]
        rw [Equiv.sum_comp fin5EquivZMod5
          (fun a : ZMod 5 => sliceSum (fun y => f (Fin.snoc y a)) (Fin.init p.1) t)]
        have hp_eq : p.1 = Fin.snoc (Fin.init p.1) 0 := by
          conv_lhs => rw [← Fin.snoc_init_self p.1, h0]
        conv_rhs => rw [hp_eq]
        exact (sliceSum_snoc_zero_top f (Fin.init p.1) t).symm
      · rw [dif_neg h0]
        have hp1 : p.1 (Fin.last r) = 1 :=
          ((canonDir_top_digit_zero_or_one p.2).1).resolve_left h0
        by_cases hinit : Fin.init p.1 = 0
        · rw [dif_pos hinit, hsum.1 t, hchild_tot t]
          have hp_eq : p.1 = Fin.snoc 0 1 := by
            conv_lhs => rw [← Fin.snoc_init_self p.1, hinit, hp1]
          conv_rhs => rw [hp_eq]
          exact (sliceSum_snoc_zero_init f t).symm
        · rw [dif_neg hinit]
          let ex := exists_unit_canonDir_of_ne_zero hinit
          let c := Classical.choose ex
          let hc := Classical.choose_spec ex
          let q := Classical.choose hc
          have hq : q ∈ canonDirs r := (Classical.choose_spec hc).1
          have hfac : Fin.init p.1 = unitScale c q := (Classical.choose_spec hc).2
          rw [hsum.2 (.inr (⟨q, hq⟩, some c, t))]
          simp only [hchild_slice]
          rw [Equiv.sum_comp fin5EquivZMod5
            (fun a : ZMod 5 =>
              sliceSum (fun y => f (Fin.snoc y a)) q (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t - a)))]
          have hp_eq : p.1 = Fin.snoc (unitScale c q) 1 := by
            conv_lhs => rw [← Fin.snoc_init_self p.1, hfac, hp1]
          conv_rhs => rw [hp_eq]
          exact (sliceSum_snoc_unitScale f c q t).symm

private theorem adds_projPrefixInterCircuit :
    ∀ r : ℕ, (projPrefixInterCircuit r).adds = projectivePrefixIntermediate r ∧
      (projPrefixInterCircuit r).negs = 0
  | 0 => by simp [projPrefixInterCircuit, projectivePrefixIntermediate]
  | r + 1 => by
    obtain ⟨ih_adds, ih_negs⟩ := adds_projPrefixInterCircuit r
    refine ⟨?_, ?_⟩
    · simp only [projPrefixInterCircuit, AddCircuit.adds_comp,
        AddCircuit.adds_copyLayer, AddCircuit.adds_mapOuter,
        AddCircuit.adds_copyAndFinSumCircuit, ih_adds, ZMod.card 5,
        Nat.zero_add, Nat.add_zero]
      have hcardS :
          Fintype.card (Unit ⊕ ({q : Vec5 r // q ∈ canonDirs r} × Option (ZMod 5)ˣ × ZMod 5)) =
          1 + (canonDirs r).card * 25 := by
        rw [Fintype.card_sum, Fintype.card_unit, Fintype.card_prod, Fintype.card_prod,
          Fintype.card_coe (canonDirs r), Fintype.card_option, card_units5_local, ZMod.card 5]
      rw [hcardS, projectivePrefixIntermediate]
      have hcanon := card_canonDirs r
      have hp : 1 ≤ 5 ^ r := Nat.one_le_pow r 5 (by decide)
      omega
    · simp only [projPrefixInterCircuit, AddCircuit.negs_comp, AddCircuit.negs_copyLayer,
        AddCircuit.negs_mapOuter, AddCircuit.negs_copyAndFinSumCircuit,
        ih_negs, Nat.mul_zero, Nat.add_zero]

private noncomputable def routeForwardStage (s : ℕ) :
    ForwardWire s →
      {t : ZMod 5 // t ≠ 0} ⊕
        (Unit ⊕ ({q : Vec5 s // q ∈ canonDirs s} × Option (ZMod 5)ˣ × {t : ZMod 5 // t ≠ 0}))
  | .inl () => .inr (.inl ())
  | .inr (p, t) =>
    if h0 : p.1 (Fin.last s) = 0 then
      .inr (.inr (⟨Fin.init p.1, init_mem_canonDirs_of_last_zero p.2 h0⟩, none, t))
    else if hinit : Fin.init p.1 = 0 then
      .inl t
    else
      let hc := Classical.choose_spec (exists_unit_canonDir_of_ne_zero hinit)
      let c := Classical.choose (exists_unit_canonDir_of_ne_zero hinit)
      let q := Classical.choose hc
      let hq := (Classical.choose_spec hc).1
      .inr (.inr (⟨q, hq⟩, some c, t))

private noncomputable def projPrefixForwardCircuit (s : ℕ) :
    AddCircuit (Vec5 (s + 1)) (ForwardWire s) :=
  let splitIn : AddCircuit (Vec5 (s + 1)) (ZMod 5 × Vec5 s) :=
    AddCircuit.copyLayer (fun ay => Fin.snoc ay.2 ay.1)
  let childPar := (projPrefixInterCircuit s).mapOuter (ZMod 5)
  let sumStep := AddCircuit.copyAndFinSumCircuit 4
    (C_out := {t : ZMod 5 // t ≠ 0})
    (S_out := Unit ⊕ ({q : Vec5 s // q ∈ canonDirs s} × Option (ZMod 5)ˣ × {t : ZMod 5 // t ≠ 0}))
    (fun t => (t.1, Sum.inl ()))
    (fun st idx =>
      match st with
      | .inl () => (fin5EquivZMod5 idx, .inl ())
      | .inr (q, none, t) => (fin5EquivZMod5 idx, .inr (q, t.1))
      | .inr (q, some c, t) =>
        (fin5EquivZMod5 idx, .inr (q, (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t.1 - fin5EquivZMod5 idx)))))
  let routeOut := AddCircuit.copyLayer (routeForwardStage s)
  ((splitIn.comp childPar).comp sumStep).comp routeOut

private theorem eval_projPrefixForwardCircuit {R : Type*} [AddCommGroup R]
    (s : ℕ) (f : Vec5 (s + 1) → R) :
    (projPrefixForwardCircuit s).eval f (.inl ()) = totalSum f ∧
    ∀ (p : {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)}) (t : {t : ZMod 5 // t ≠ 0}),
      (projPrefixForwardCircuit s).eval f (.inr (p, t)) = sliceSum f p.1 t.1 := by
  have ih := fun (a : ZMod 5) =>
    eval_projPrefixInterCircuit s (fun y : Vec5 s => f (Fin.snoc y a))
  let childEnv : ZMod 5 × InterWire s → R :=
    ((projPrefixInterCircuit s).mapOuter (ZMod 5)).eval
      (fun ay : ZMod 5 × Vec5 s => f (Fin.snoc ay.2 ay.1))
  have hchild_tot : ∀ a : ZMod 5, childEnv (a, .inl ()) =
      totalSum (fun y : Vec5 s => f (Fin.snoc y a)) := by
    intro a
    simpa [childEnv, AddCircuit.eval_mapOuter] using (ih a).1
  have hchild_slice : ∀ (a : ZMod 5) (q : {q : Vec5 s // q ∈ canonDirs s}) (r : ZMod 5),
      childEnv (a, .inr (q, r)) = sliceSum (fun y : Vec5 s => f (Fin.snoc y a)) q.1 r := by
    intro a q r
    simpa [childEnv, AddCircuit.eval_mapOuter] using (ih a).2 q r
  have hsum := AddCircuit.eval_copyAndFinSumCircuit 4
    (C_out := {t : ZMod 5 // t ≠ 0})
    (S_out := Unit ⊕ ({q : Vec5 s // q ∈ canonDirs s} × Option (ZMod 5)ˣ × {t : ZMod 5 // t ≠ 0}))
    (fun t => (t.1, Sum.inl ()))
    (fun st idx =>
      match st with
      | .inl () => (fin5EquivZMod5 idx, .inl ())
      | .inr (q, none, t) => (fin5EquivZMod5 idx, .inr (q, t.1))
      | .inr (q, some c, t) =>
        (fin5EquivZMod5 idx, .inr (q, (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t.1 - fin5EquivZMod5 idx)))))
    childEnv
  refine ⟨?_, ?_⟩
  · simp only [projPrefixForwardCircuit, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
    dsimp only [routeForwardStage]
    rw [hsum.2 (.inl ())]
    simp only [hchild_tot]
    rw [Equiv.sum_comp fin5EquivZMod5 (fun a : ZMod 5 => totalSum (fun y => f (Fin.snoc y a)))]
    exact (totalSum_snoc f).symm
  · intro p t
    simp only [projPrefixForwardCircuit, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
    dsimp only [routeForwardStage]
    by_cases h0 : p.1 (Fin.last s) = 0
    · rw [dif_pos h0, hsum.2 (.inr (⟨Fin.init p.1, init_mem_canonDirs_of_last_zero p.2 h0⟩, none, t))]
      simp only [hchild_slice]
      rw [Equiv.sum_comp fin5EquivZMod5
        (fun a : ZMod 5 => sliceSum (fun y => f (Fin.snoc y a)) (Fin.init p.1) t.1)]
      have hp_eq : p.1 = Fin.snoc (Fin.init p.1) 0 := by
        conv_lhs => rw [← Fin.snoc_init_self p.1, h0]
      conv_rhs => rw [hp_eq]
      exact (sliceSum_snoc_zero_top f (Fin.init p.1) t.1).symm
    · rw [dif_neg h0]
      have hp1 : p.1 (Fin.last s) = 1 :=
        ((canonDir_top_digit_zero_or_one p.2).1).resolve_left h0
      by_cases hinit : Fin.init p.1 = 0
      · rw [dif_pos hinit, hsum.1 t, hchild_tot t.1]
        have hp_eq : p.1 = Fin.snoc 0 1 := by
          conv_lhs => rw [← Fin.snoc_init_self p.1, hinit, hp1]
        conv_rhs => rw [hp_eq]
        exact (sliceSum_snoc_zero_init f t.1).symm
      · rw [dif_neg hinit]
        let ex := exists_unit_canonDir_of_ne_zero hinit
        let c := Classical.choose ex
        let hc := Classical.choose_spec ex
        let q := Classical.choose hc
        have hq : q ∈ canonDirs s := (Classical.choose_spec hc).1
        have hfac : Fin.init p.1 = unitScale c q := (Classical.choose_spec hc).2
        rw [hsum.2 (.inr (⟨q, hq⟩, some c, t))]
        simp only [hchild_slice]
        rw [Equiv.sum_comp fin5EquivZMod5
          (fun a : ZMod 5 =>
            sliceSum (fun y => f (Fin.snoc y a)) q (((c⁻¹ : (ZMod 5)ˣ) : ZMod 5) * (t.1 - a)))]
        have hp_eq : p.1 = Fin.snoc (unitScale c q) 1 := by
          conv_lhs => rw [← Fin.snoc_init_self p.1, hfac, hp1]
        conv_rhs => rw [hp_eq]
        exact (sliceSum_snoc_unitScale f c q t.1).symm

private theorem adds_projPrefixForwardCircuit (s : ℕ) :
    (projPrefixForwardCircuit s).adds = projectivePrefixForward s ∧
    (projPrefixForwardCircuit s).negs = 0 := by
  obtain ⟨ih_adds, ih_negs⟩ := adds_projPrefixInterCircuit s
  refine ⟨?_, ?_⟩
  · simp only [projPrefixForwardCircuit, AddCircuit.adds_comp,
      AddCircuit.adds_copyLayer, AddCircuit.adds_mapOuter,
      AddCircuit.adds_copyAndFinSumCircuit, ih_adds, ZMod.card 5,
      Nat.zero_add, Nat.add_zero]
    have hcardS :
        Fintype.card
          (Unit ⊕ ({q : Vec5 s // q ∈ canonDirs s} × Option (ZMod 5)ˣ × {t : ZMod 5 // t ≠ 0})) =
        1 + (canonDirs s).card * 20 := by
      rw [Fintype.card_sum, Fintype.card_unit, Fintype.card_prod, Fintype.card_prod,
        Fintype.card_coe (canonDirs s), Fintype.card_option, card_units5_local, card_nonzero5_local]
    rw [hcardS, projectivePrefixForward]
    have hcanon := card_canonDirs s
    have hp : 1 ≤ 5 ^ s := Nat.one_le_pow s 5 (by decide)
    omega
  · simp only [projPrefixForwardCircuit, AddCircuit.negs_comp, AddCircuit.negs_copyLayer,
      AddCircuit.negs_mapOuter, AddCircuit.negs_copyAndFinSumCircuit,
      ih_negs, Nat.mul_zero, Nat.add_zero]

private theorem projectivePrefixForward_le_pruned (s : ℕ) :
    projectivePrefixForward s ≤ prunedRadixAddsPerVec (s + 1) ∧
    (2 ≤ s → projectivePrefixForward s < prunedRadixAddsPerVec (s + 1)) := by
  rcases s with _ | _ | m
  · decide
  · decide
  · change projectivePrefixForward (m + 2) ≤ prunedRadixAddsPerVec (m + 3) ∧
      (2 ≤ m + 2 → projectivePrefixForward (m + 2) < prunedRadixAddsPerVec (m + 3))
    have hpr : prunedRadixAddsPerVec (m + 3) = 20 * (m + 1) * 5 ^ (m + 3) + 104 := rfl
    have h4 : 4 * projectivePrefixForward (m + 2) + 25 * 5 ^ (m + 3) =
        20 * (m + 3) * 5 ^ (m + 3) + 41 := projectivePrefix_forward_formula (m + 2)
    have hlt4 : 4 * projectivePrefixForward (m + 2) < 4 * prunedRadixAddsPerVec (m + 3) := by
      rw [hpr]
      have hgap :
          4 * (20 * (m + 1) * 5 ^ (m + 3) + 104) + 25 * 5 ^ (m + 3) =
          (20 * (m + 3) * 5 ^ (m + 3) + 41) + (60 * m * 5 ^ (m + 3) + 45 * 5 ^ (m + 3) + 375) := by
        ring
      omega
    exact ⟨by omega, fun _ => by omega⟩

/-- **Counted Universal `[AddCommGroup R]` Circuit Executing the Canonical Projective-Prefix
Radix-5 Hyperplane Transform (`counted_projectivePrefix_radix5_addCircuit_exact`):**
For every dimension `d = s + 1`, there exists a single uniform pure-addition circuit
`C : AddCircuit (Vec5 (s + 1)) (Unit ⊕ ({p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)} × {t : ZMod 5 // t ≠ 0}))`
(`0` multiplications and `C.negs = 0` unary negations) that simultaneously evaluates the global sum
`totalSum f` and all `5^(s + 1) - 1` canonical nonzero-residue hyperplane slice sums
`sliceSum f p.1 t.1` over **every** `[AddCommGroup R]` and input `f : Vec5 (s + 1) → R` using
`C.adds = projectivePrefixForward s` binary additions (`4 * C.adds + 25 * 5^(s + 1) = 20 * (s + 1) * 5^(s + 1) + 41`,
strictly below final-stage-only `prunedRadixAddsPerVec (s + 1)` for all `s ≥ 2`). -/
theorem counted_projectivePrefix_radix5_addCircuit_exact (s : ℕ) :
    ∃ C : AddCircuit (Vec5 (s + 1))
      (Unit ⊕ ({p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)} × {t : ZMod 5 // t ≠ 0})),
      (∀ {R : Type} [AddCommGroup R] (f : Vec5 (s + 1) → R),
        C.eval f (.inl ()) = totalSum f ∧
        ∀ (p : {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)}) (t : {t : ZMod 5 // t ≠ 0}),
          C.eval f (.inr (p, t)) = sliceSum f p.1 t.1) ∧
      C.negs = 0 ∧
      C.adds = projectivePrefixForward s ∧
      4 * C.adds + 25 * 5 ^ (s + 1) = 20 * (s + 1) * 5 ^ (s + 1) + 41 ∧
      (2 ≤ s → C.adds < prunedRadixAddsPerVec (s + 1)) := by
  refine ⟨projPrefixForwardCircuit s, fun f => eval_projPrefixForwardCircuit s f,
    (adds_projPrefixForwardCircuit s).2, (adds_projPrefixForwardCircuit s).1, ?_, ?_⟩
  · rw [(adds_projPrefixForwardCircuit s).1]
    exact projectivePrefix_forward_formula s
  · intro hs
    rw [(adds_projPrefixForwardCircuit s).1]
    exact (projectivePrefixForward_le_pruned s).2 hs

/-- `N × N` (`N = 5^d`) four-tap hyperplane-incidence operator
`A_{i, x} = ∑_{r < 4} w_{i, r} · 1[⟨p_{i, r}, x⟩ = t_{i, r}]`. -/
def pureFourTapMatrix {R : Type*} [AddCommMonoid R] {d : ℕ}
    (p_tap : Vec5 d → Fin 4 → {p : Vec5 d // p ∈ canonDirs d})
    (t_tap : Vec5 d → Fin 4 → {t : ZMod 5 // t ≠ 0})
    (w_tap : Vec5 d → Fin 4 → R) : Matrix (Vec5 d) (Vec5 d) R :=
  Matrix.of fun i x =>
    ∑ r : Fin 4, if dot5 (p_tap i r).1 x = (t_tap i r).1 then w_tap i r else 0

/-- `N × N` (`N = 5^d`) four-term hybrid affine-incidence operator
`A_{i, x} = u_i + v_x + ∑_{r < k} w_tap_{i, r} · 1[⟨p_{i, r}, x⟩ = t_{i, r}] + ∑_{q < e} w_res_{i, q} · 1[x = col_res_{i, q}]`. -/
def hybridIncidenceMatrix {R : Type*} [AddCommMonoid R] {d k e : ℕ}
    (u v : Vec5 d → R)
    (p_tap : Vec5 d → Fin k → {p : Vec5 d // p ∈ canonDirs d})
    (t_tap : Vec5 d → Fin k → {t : ZMod 5 // t ≠ 0})
    (w_tap : Vec5 d → Fin k → R)
    (col_res : Vec5 d → Fin e → Vec5 d)
    (w_res : Vec5 d → Fin e → R) : Matrix (Vec5 d) (Vec5 d) R :=
  Matrix.of fun i x =>
    u i + v x +
    (∑ r : Fin k, if dot5 (p_tap i r).1 x = (t_tap i r).1 then w_tap i r else 0) +
    (∑ q : Fin e, if x = col_res i q then w_res i q else 0)

private def liftRightAddCircuit (L : Type) [Fintype L] :
    {W₁ W₂ : Type} → AddCircuit W₁ W₂ → AddCircuit (L ⊕ W₁) (L ⊕ W₂)
  | _, _, .id _ => .id _
  | _, _, .step inst layer rest =>
    .step (@instFintypeSum L _ _ inst)
      (Sum.elim (fun l => .copy (.inl l)) (fun r => (layer r).mapWire Sum.inr))
      (liftRightAddCircuit L rest)

private theorem eval_liftRightAddCircuit {R : Type*} [AddCommGroup R] (L : Type) [Fintype L]
    {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) (env : L ⊕ W₁ → R) :
    (∀ l : L, (liftRightAddCircuit L c).eval env (.inl l) = env (.inl l)) ∧
    (∀ w₂ : W₂, (liftRightAddCircuit L c).eval env (.inr w₂) = c.eval (fun w₁ => env (.inr w₁)) w₂) := by
  induction c with
  | id _ => exact ⟨fun _ => rfl, fun _ => rfl⟩
  | step _ layer rest ih =>
    simp only [liftRightAddCircuit, AddCircuit.eval]
    have hnext := ih (fun lw => (Sum.elim (fun l => AddOp.copy (Sum.inl l))
      (fun r => (layer r).mapWire Sum.inr) lw).eval env)
    refine ⟨fun l => ?_, fun w₂ => ?_⟩
    · rw [hnext.1 l]
      rfl
    · rw [hnext.2 w₂]
      congr 1
      funext u
      simp [AddOp.eval_mapWire]

private theorem adds_liftRightAddCircuit (L : Type) [Fintype L]
    {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) :
    (liftRightAddCircuit L c).adds = c.adds ∧
    (liftRightAddCircuit L c).negs = c.negs := by
  induction c with
  | id _ => exact ⟨rfl, rfl⟩
  | step inst layer rest ih =>
    simp only [liftRightAddCircuit, AddCircuit.adds, AddCircuit.negs, ih.1, ih.2]
    have hadd :
        ((@Finset.univ (L ⊕ _) (@instFintypeSum L _ _ inst)).filter
          (fun lw =>
            (Sum.elim (fun l => AddOp.copy (Sum.inl l))
              (fun r => (layer r).mapWire Sum.inr) lw).isAdd = true)).card =
        ((@Finset.univ _ inst).filter (fun r => (layer r).isAdd = true)).card := by
      have hmap :
          (@Finset.univ (L ⊕ _) (@instFintypeSum L _ _ inst)).filter
            (fun lw =>
              (Sum.elim (fun l => AddOp.copy (Sum.inl l))
                (fun r => (layer r).mapWire Sum.inr) lw).isAdd = true) =
          ((@Finset.univ _ inst).filter (fun r => (layer r).isAdd = true)).map
            ⟨@Sum.inr L _, @Sum.inr_injective L _⟩ := by
        ext lw
        rw [Finset.mem_filter, Finset.mem_map]
        rcases lw with l | r
        · simp [AddOp.isAdd, @Finset.mem_univ (L ⊕ _) (@instFintypeSum L _ _ inst)]
        · simp [Finset.mem_filter, @Finset.mem_univ _ inst,
            @Finset.mem_univ (L ⊕ _) (@instFintypeSum L _ _ inst)]
      rw [hmap, Finset.card_map]
    have hneg :
        ((@Finset.univ (L ⊕ _) (@instFintypeSum L _ _ inst)).filter
          (fun lw =>
            (Sum.elim (fun l => AddOp.copy (Sum.inl l))
              (fun r => (layer r).mapWire Sum.inr) lw).isNeg = true)).card =
        ((@Finset.univ _ inst).filter (fun r => (layer r).isNeg = true)).card := by
      have hmap :
          (@Finset.univ (L ⊕ _) (@instFintypeSum L _ _ inst)).filter
            (fun lw =>
              (Sum.elim (fun l => AddOp.copy (Sum.inl l))
                (fun r => (layer r).mapWire Sum.inr) lw).isNeg = true) =
          ((@Finset.univ _ inst).filter (fun r => (layer r).isNeg = true)).map
            ⟨@Sum.inr L _, @Sum.inr_injective L _⟩ := by
        ext lw
        rw [Finset.mem_filter, Finset.mem_map]
        rcases lw with l | r
        · simp [AddOp.isNeg, @Finset.mem_univ (L ⊕ _) (@instFintypeSum L _ _ inst)]
        · simp [Finset.mem_filter, @Finset.mem_univ _ inst,
            @Finset.mem_univ (L ⊕ _) (@instFintypeSum L _ _ inst)]
      rw [hmap, Finset.card_map]
    exact ⟨by rw [hadd], by rw [hneg]⟩

/-- **Counted Uniform `RingCircuit` Executing Four-Tap `𝔽_5^d` Incidence Matrix Multiplication Below
`(1/2) N^(9/4)` Multiplications and Total Gates (`counted_pureFourTap_ringCircuit_crossings_exact`):**
For every dimension `d = s + 1` (`N = 5^(s + 1)`) and every 4-tap hyperplane assignment `(p_tap, t_tap)`,
there exists a single uniform algebraic circuit `C` over `[CommRing R]` computing
`(pureFourTapMatrix p_tap t_tap w_tap * B) i j` for all tap weights `w_tap` and dense right operands `B`
with `C.negs = 0`, exact multiplication gate count `C.muls = 4 * (5^(s + 1))^2`, and exact total
gate count `C.totalOps = projectivePrefixFourTapOps s` — certifying `(2 * C.muls)^4 < (5^6)^9`
at `N = 15,625` (`s = 5`), sharp total-gate crossing `< N^(9/4)` at `d = 10` (`s = 9`), and
sharp half-gate crossing `< (1/2) N^(9/4)` at `d = 12` (`s = 11`). -/
theorem counted_pureFourTap_ringCircuit_crossings_exact :
    (∀ (s : ℕ)
       (p_tap : Vec5 (s + 1) → Fin 4 → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
       (t_tap : Vec5 (s + 1) → Fin 4 → {t : ZMod 5 // t ≠ 0}),
      ∃ C : RingCircuit
        ((Vec5 (s + 1) × Fin 4) ⊕ (Vec5 (s + 1) × Vec5 (s + 1)))
        (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R]
           (w_tap : Vec5 (s + 1) → Fin 4 → R)
           (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R)
           (i j : Vec5 (s + 1)),
          C.eval (Sum.elim (fun ir => w_tap ir.1 ir.2) (fun xj => B xj.1 xj.2)) (i, j) =
            (pureFourTapMatrix p_tap t_tap w_tap * B) i j) ∧
        C.negs = 0 ∧
        C.muls = 4 * (5 ^ (s + 1)) ^ 2 ∧
        C.totalOps = projectivePrefixFourTapOps s) ∧
    (2 * (4 * (5 ^ 6) ^ 2)) ^ 4 < (5 ^ 6) ^ 9 ∧
    projectivePrefixFourTapOps 5 = 7507484375 ∧
    (5 ^ 9) ^ 9 ≤ (projectivePrefixFourTapOps 8) ^ 4 ∧
    (projectivePrefixFourTapOps 9) ^ 4 < (5 ^ 10) ^ 9 ∧
    (5 ^ 11) ^ 9 ≤ (2 * projectivePrefixFourTapOps 10) ^ 4 ∧
    (2 * projectivePrefixFourTapOps 11) ^ 4 < (5 ^ 12) ^ 9 := by
  refine ⟨?_, by decide, by decide,
    (projectivePrefix_fourTap_crossings).1,
    (projectivePrefix_fourTap_crossings).2.1,
    (projectivePrefix_fourTap_crossings).2.2.1,
    (projectivePrefix_fourTap_crossings).2.2.2⟩
  intro s p_tap t_tap
  let d := s + 1
  let stage1Add :
      AddCircuit
        ((Vec5 d × Fin 4) ⊕ (Vec5 d × Vec5 d))
        ((Vec5 d × Fin 4) ⊕ (Vec5 d × ForwardWire s)) :=
    (AddCircuit.copyLayer
      (Sum.elim
        (fun ir : Vec5 d × Fin 4 => Sum.inl ir)
        (fun jx : Vec5 d × Vec5 d => Sum.inr (jx.2, jx.1)))).comp
      (liftRightAddCircuit (Vec5 d × Fin 4) ((projPrefixForwardCircuit s).mapOuter (Vec5 d)))
  let mulLayer : (Vec5 d × Vec5 d × Fin 4) → RingOp ((Vec5 d × Fin 4) ⊕ (Vec5 d × ForwardWire s)) :=
    fun ijr => .mul (.inl (ijr.1, ijr.2.2)) (.inr (ijr.2.1, .inr (p_tap ijr.1 ijr.2.2, t_tap ijr.1 ijr.2.2)))
  let sumAdd : AddCircuit (Vec5 d × Vec5 d × Fin 4) (Vec5 d × Vec5 d) :=
    (AddCircuit.copyAndFinSumCircuit 3
      (C_out := Empty) (S_out := Vec5 d × Vec5 d)
      Empty.elim (fun ij r => (ij.1, ij.2, r))).comp
    (AddCircuit.copyLayer Sum.inr)
  let C := (RingCircuit.ofAddCircuit stage1Add).comp
    (.step inferInstance mulLayer (RingCircuit.ofAddCircuit sumAdd))
  refine ⟨C, ?_, ?_, ?_, ?_⟩
  · intro R _ w_tap B i j
    let env0 : (Vec5 d × Fin 4) ⊕ (Vec5 d × Vec5 d) → R :=
      Sum.elim (fun ir => w_tap ir.1 ir.2) (fun xj => B xj.1 xj.2)
    have hlift := eval_liftRightAddCircuit (Vec5 d × Fin 4)
      ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
      ((AddCircuit.copyLayer
        (Sum.elim (fun ir : Vec5 d × Fin 4 => Sum.inl ir)
          (fun jx : Vec5 d × Vec5 d => Sum.inr (jx.2, jx.1)))).eval env0)
    have hsum := AddCircuit.eval_copyAndFinSumCircuit 3
      (C_out := Empty) (S_out := Vec5 d × Vec5 d)
      Empty.elim (fun ij r => (ij.1, ij.2, r))
      (fun ijr => (mulLayer ijr).eval (stage1Add.eval env0))
    simp only [C, RingCircuit.eval_comp, RingCircuit.eval_ofAddCircuit, RingCircuit.eval,
      sumAdd, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
    rw [hsum.2 (i, j)]
    have hterm : ∀ r : Fin 4,
        (mulLayer (i, j, r)).eval (stage1Add.eval env0) =
        w_tap i r * sliceSum (fun x => B x j) (p_tap i r).1 (t_tap i r).1 := by
      intro r
      simp only [mulLayer, RingOp.eval, stage1Add, AddCircuit.eval_comp]
      rw [hlift.1 (i, r), hlift.2 (j, .inr (p_tap i r, t_tap i r)), AddCircuit.eval_mapOuter]
      have hf := (eval_projPrefixForwardCircuit s (fun x => B x j)).2 (p_tap i r) (t_tap i r)
      simpa [env0] using congrArg (fun z => w_tap i r * z) hf
    simp_rw [hterm]
    simp only [Matrix.mul_apply, pureFourTapMatrix, Matrix.of_apply, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro r _
    unfold sliceSum
    rw [Finset.mul_sum, Finset.sum_filter]
    apply Finset.sum_congr rfl
    intro x _
    by_cases h : dot5 (p_tap i r).1 x = (t_tap i r).1 <;> simp [h]
  · have hl := adds_liftRightAddCircuit (Vec5 d × Fin 4)
      ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
    have hm_neg :
        ((Finset.univ : Finset (Vec5 d × Vec5 d × Fin 4)).filter
          (fun ijr => (mulLayer ijr).isNeg = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      intro ijr _
      exact Bool.false_ne_true
    simp [C, stage1Add, sumAdd, RingCircuit.negs, hl.2,
      (adds_projPrefixForwardCircuit s).2, AddCircuit.negs_copyAndFinSumCircuit, hm_neg]
  · have hm_mul :
        ((Finset.univ : Finset (Vec5 d × Vec5 d × Fin 4)).filter
          (fun ijr => (mulLayer ijr).isMul = true)) = Finset.univ := by
      rw [Finset.filter_eq_self]
      intro ijr _
      rfl
    simp only [C, RingCircuit.muls_comp, RingCircuit.muls_ofAddCircuit, RingCircuit.muls,
      hm_mul, Finset.card_univ, Fintype.card_prod, card_vec5_local, Fintype.card_fin]
    ring
  · have hl := adds_liftRightAddCircuit (Vec5 d × Fin 4)
      ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
    have hm_mul :
        ((Finset.univ : Finset (Vec5 d × Vec5 d × Fin 4)).filter
          (fun ijr => (mulLayer ijr).isMul = true)) = Finset.univ := by
      rw [Finset.filter_eq_self]
      intro ijr _
      rfl
    have hm_add :
        ((Finset.univ : Finset (Vec5 d × Vec5 d × Fin 4)).filter
          (fun ijr => (mulLayer ijr).isAdd = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      intro ijr _
      exact Bool.false_ne_true
    simp only [RingCircuit.totalOps, C, RingCircuit.muls_comp, RingCircuit.adds_comp,
      RingCircuit.muls_ofAddCircuit, RingCircuit.adds_ofAddCircuit,
      RingCircuit.muls, RingCircuit.adds, hm_mul, hm_add, Finset.card_empty,
      stage1Add, sumAdd, AddCircuit.adds_comp, AddCircuit.adds_copyLayer,
      hl.1, AddCircuit.adds_mapOuter, (adds_projPrefixForwardCircuit s).1,
      AddCircuit.adds_copyAndFinSumCircuit, Finset.card_univ, Fintype.card_prod,
      card_vec5_local, Fintype.card_fin, projectivePrefixFourTapOps, d]
    ring

/-- Input wire bundle `(u, v, w_tap, w_res, B)` for the four-term hybrid incidence `RingCircuit`. -/
abbrev HybridCircuitIn (d k e : ℕ) :=
  Vec5 d ⊕ Vec5 d ⊕ (Vec5 d × Fin k) ⊕ (Vec5 d × Fin e) ⊕ (Vec5 d × Vec5 d)

/-- **Counted Uniform `RingCircuit` Executing Four-Term Hybrid Affine-Incidence Matrix Products
Below `(1/2) N^(9/4)` (`counted_hybrid_incidence_ringCircuit_sub225_exact`):**
For every dimension `d = s + 1` (`N = 5^(s + 1)`), every per-row tap count `k`, every per-row
exception count `e`, tap assignment `(p_tap, t_tap)`, and exception coordinates `col_res`, there
exists a single uniform algebraic circuit `C` over `[CommRing R]` computing
`(hybridIncidenceMatrix u v p_tap t_tap w_tap col_res w_res * B) i j` across all `(u, v, w_tap, w_res, B)`
with `C.negs = 0`, exact multiplication count `C.muls = hybridMuls (s + 1) k e = (2 + k + e) * N^2`,
and `C.totalOps ≤ hybridPrunedTotalOps (s + 1) k e ≤ hybridTotalOps (s + 1) k e` — certifying
`< (1/2) N^(9/4)` multiplications at `N = 15,625` (`s = 5`) for `k + e ≤ 2` and universal
all-`(k, e)` asymptotic half-gate total-operation crossing `(2 * (C s).totalOps)^4 < (5^(s + 1))^9`. -/
theorem counted_hybrid_incidence_ringCircuit_sub225_exact (k e : ℕ) :
    (∀ (s : ℕ)
       (p_tap : Vec5 (s + 1) → Fin k → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
       (t_tap : Vec5 (s + 1) → Fin k → {t : ZMod 5 // t ≠ 0})
       (col_res : Vec5 (s + 1) → Fin e → Vec5 (s + 1)),
      ∃ C : RingCircuit (HybridCircuitIn (s + 1) k e) (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R]
           (u v : Vec5 (s + 1) → R)
           (w_tap : Vec5 (s + 1) → Fin k → R)
           (w_res : Vec5 (s + 1) → Fin e → R)
           (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R)
           (i j : Vec5 (s + 1)),
          C.eval
            (Sum.elim u (Sum.elim v (Sum.elim (fun ir => w_tap ir.1 ir.2)
              (Sum.elim (fun iq => w_res iq.1 iq.2) (fun xj => B xj.1 xj.2))))) (i, j) =
            (hybridIncidenceMatrix u v p_tap t_tap w_tap col_res w_res * B) i j) ∧
        C.negs = 0 ∧
        C.muls = hybridMuls (s + 1) k e ∧
        C.totalOps ≤ hybridPrunedTotalOps (s + 1) k e ∧
        C.totalOps ≤ hybridTotalOps (s + 1) k e ∧
        (s = 5 → k + e ≤ 2 → (2 * C.muls) ^ 4 < (orderN 6) ^ 9)) ∧
    ∃ s₀ : ℕ, ∀ s ≥ s₀,
      ∀ (p_tap : Vec5 (s + 1) → Fin k → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
        (t_tap : Vec5 (s + 1) → Fin k → {t : ZMod 5 // t ≠ 0})
        (col_res : Vec5 (s + 1) → Fin e → Vec5 (s + 1)),
      ∃ C : RingCircuit (HybridCircuitIn (s + 1) k e) (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R]
           (u v : Vec5 (s + 1) → R)
           (w_tap : Vec5 (s + 1) → Fin k → R)
           (w_res : Vec5 (s + 1) → Fin e → R)
           (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R)
           (i j : Vec5 (s + 1)),
          C.eval
            (Sum.elim u (Sum.elim v (Sum.elim (fun ir => w_tap ir.1 ir.2)
              (Sum.elim (fun iq => w_res iq.1 iq.2) (fun xj => B xj.1 xj.2))))) (i, j) =
            (hybridIncidenceMatrix u v p_tap t_tap w_tap col_res w_res * B) i j) ∧
        (2 * C.totalOps) ^ 4 < (orderN (s + 1)) ^ 9 := by
  have hbuild :
      ∀ (s : ℕ)
        (p_tap : Vec5 (s + 1) → Fin k → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
        (t_tap : Vec5 (s + 1) → Fin k → {t : ZMod 5 // t ≠ 0})
        (col_res : Vec5 (s + 1) → Fin e → Vec5 (s + 1)),
      ∃ C : RingCircuit (HybridCircuitIn (s + 1) k e) (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R]
           (u v : Vec5 (s + 1) → R)
           (w_tap : Vec5 (s + 1) → Fin k → R)
           (w_res : Vec5 (s + 1) → Fin e → R)
           (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R)
           (i j : Vec5 (s + 1)),
          C.eval
            (Sum.elim u (Sum.elim v (Sum.elim (fun ir => w_tap ir.1 ir.2)
              (Sum.elim (fun iq => w_res iq.1 iq.2) (fun xj => B xj.1 xj.2))))) (i, j) =
            (hybridIncidenceMatrix u v p_tap t_tap w_tap col_res w_res * B) i j) ∧
        C.negs = 0 ∧
        C.muls = hybridMuls (s + 1) k e ∧
        C.totalOps ≤ hybridPrunedTotalOps (s + 1) k e ∧
        C.totalOps ≤ hybridTotalOps (s + 1) k e ∧
        (s = 5 → k + e ≤ 2 → (2 * C.muls) ^ 4 < (orderN 6) ^ 9) := by
    intro s p_tap t_tap col_res
    let d := s + 1
    let LeftPass := HybridCircuitIn d k e
    let route1 : AddCircuit (HybridCircuitIn d k e) (LeftPass ⊕ (Vec5 d × Vec5 d)) :=
      AddCircuit.copyLayer
        (Sum.elim id (fun jx : Vec5 d × Vec5 d => Sum.inr (Sum.inr (Sum.inr (Sum.inr (jx.2, jx.1))))))
    let stage1Add : AddCircuit (HybridCircuitIn d k e) (LeftPass ⊕ (Vec5 d × ForwardWire s)) :=
      route1.comp (liftRightAddCircuit LeftPass ((projPrefixForwardCircuit s).mapOuter (Vec5 d)))
    let MulWire :=
      (Vec5 d × Vec5 d) ⊕ (Vec5 d × Vec5 d) ⊕
      (Vec5 d × Vec5 d × Fin k) ⊕ (Vec5 d × Vec5 d × Fin e)
    let mulLayer : MulWire → RingOp (LeftPass ⊕ (Vec5 d × ForwardWire s)) :=
      Sum.elim
        (fun ij => .mul (.inl (.inl ij.1)) (.inr (ij.2, .inl ())))
        (Sum.elim
          (fun xj => .mul (.inl (.inr (.inl xj.1)))
            (.inl (.inr (.inr (.inr (.inr xj))))))
          (Sum.elim
            (fun ijr => .mul (.inl (.inr (.inr (.inl (ijr.1, ijr.2.2)))))
              (.inr (ijr.2.1, .inr (p_tap ijr.1 ijr.2.2, t_tap ijr.1 ijr.2.2))))
            (fun ijq => .mul (.inl (.inr (.inr (.inr (.inl (ijq.1, ijq.2.2))))))
              (.inl (.inr (.inr (.inr (.inr (col_res ijq.1 ijq.2.2, ijq.2.1)))))))))
    let PassAfterV :=
      (Vec5 d × Vec5 d) ⊕ (Vec5 d × Vec5 d × Fin k) ⊕ (Vec5 d × Vec5 d × Fin e)
    let eVec : Fin (Fintype.card (Vec5 d)) ≃ Vec5 d := (Fintype.equivFin (Vec5 d)).symm
    let vSumAdd : AddCircuit MulWire (PassAfterV ⊕ Vec5 d) :=
      AddCircuit.copyAndGeneralFinSumCircuit (Fintype.card (Vec5 d))
        (C_out := PassAfterV) (S_out := Vec5 d)
        (Sum.elim Sum.inl (Sum.elim (fun ijr => .inr (.inr (.inl ijr)))
          (fun ijq => .inr (.inr (.inr ijq)))))
        (fun j idx => .inr (.inl (eVec idx, j)))
    let finalSumAdd : AddCircuit (PassAfterV ⊕ Vec5 d) (Vec5 d × Vec5 d) :=
      (AddCircuit.copyAndFinSumCircuit (1 + k + e)
        (C_out := Empty) (S_out := Vec5 d × Vec5 d)
        Empty.elim
        (fun ij idx =>
          if h0 : idx.val = 0 then .inl (.inl ij)
          else if h1 : idx.val = 1 then .inr ij.2
          else if hk : idx.val - 2 < k then .inl (.inr (.inl (ij.1, ij.2, ⟨idx.val - 2, hk⟩)))
          else .inl (.inr (.inr (ij.1, ij.2, ⟨idx.val - 2 - k, by omega⟩))))).comp
      (AddCircuit.copyLayer Sum.inr)
    let C := (RingCircuit.ofAddCircuit stage1Add).comp
      (.step inferInstance mulLayer (RingCircuit.ofAddCircuit (vSumAdd.comp finalSumAdd)))
    refine ⟨C, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro R _ u v w_tap w_res B i j
      let env0 : HybridCircuitIn d k e → R :=
        Sum.elim u (Sum.elim v (Sum.elim (fun ir => w_tap ir.1 ir.2)
          (Sum.elim (fun iq => w_res iq.1 iq.2) (fun xj => B xj.1 xj.2))))
      have hlift := eval_liftRightAddCircuit LeftPass
        ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
        (route1.eval env0)
      let envMul : MulWire → R := fun mw => (mulLayer mw).eval (stage1Add.eval env0)
      have hvSum := AddCircuit.eval_copyAndGeneralFinSumCircuit (Fintype.card (Vec5 d))
        (C_out := PassAfterV) (S_out := Vec5 d)
        (Sum.elim Sum.inl (Sum.elim (fun ijr => .inr (.inr (.inl ijr)))
          (fun ijq => .inr (.inr (.inr ijq)))))
        (fun j idx => .inr (.inl (eVec idx, j)))
        envMul
      have hfinal := AddCircuit.eval_copyAndFinSumCircuit (1 + k + e)
        (C_out := Empty) (S_out := Vec5 d × Vec5 d)
        Empty.elim
        (fun ij idx =>
          if h0 : idx.val = 0 then .inl (.inl ij)
          else if h1 : idx.val = 1 then .inr ij.2
          else if hk : idx.val - 2 < k then .inl (.inr (.inl (ij.1, ij.2, ⟨idx.val - 2, hk⟩)))
          else .inl (.inr (.inr (ij.1, ij.2, ⟨idx.val - 2 - k, by omega⟩))))
        (vSumAdd.eval envMul)
      simp only [C, RingCircuit.eval_comp, RingCircuit.eval_ofAddCircuit, RingCircuit.eval,
        finalSumAdd, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
      rw [hfinal.2 (i, j)]
      have hu_val : vSumAdd.eval envMul (.inl (.inl (i, j))) = u i * totalSum (fun x => B x j) := by
        rw [hvSum.1 (.inl (i, j))]
        simp only [envMul, mulLayer, Sum.elim_inl, RingOp.eval, stage1Add, AddCircuit.eval_comp]
        rw [hlift.1 (.inl i), hlift.2 (j, .inl ()), AddCircuit.eval_mapOuter]
        have hf := (eval_projPrefixForwardCircuit s (fun x => B x j)).1
        simpa [route1, env0] using congrArg (fun z => u i * z) hf
      have hv_val : vSumAdd.eval envMul (.inr j) = ∑ x : Vec5 d, v x * B x j := by
        rw [hvSum.2 j]
        have h1 : ∀ idx : Fin (Fintype.card (Vec5 d)),
            envMul (.inr (.inl (eVec idx, j))) = v (eVec idx) * B (eVec idx) j := by
          intro idx
          simp only [envMul, mulLayer, Sum.elim_inr, Sum.elim_inl, RingOp.eval,
            stage1Add, AddCircuit.eval_comp]
          rw [hlift.1 (.inr (.inl (eVec idx))),
            hlift.1 (.inr (.inr (.inr (.inr (eVec idx, j)))))]
          rfl
        simp_rw [h1]
        exact Equiv.sum_comp eVec (fun x => v x * B x j)
      have htap_val : ∀ r : Fin k,
          vSumAdd.eval envMul (.inl (.inr (.inl (i, j, r)))) =
          w_tap i r * sliceSum (fun x => B x j) (p_tap i r).1 (t_tap i r).1 := by
        intro r
        rw [hvSum.1 (.inr (.inl (i, j, r)))]
        simp only [envMul, mulLayer, Sum.elim_inr, Sum.elim_inl, RingOp.eval,
          stage1Add, AddCircuit.eval_comp]
        rw [hlift.1 (.inr (.inr (.inl (i, r)))),
          hlift.2 (j, .inr (p_tap i r, t_tap i r)), AddCircuit.eval_mapOuter]
        have hf := (eval_projPrefixForwardCircuit s (fun x => B x j)).2 (p_tap i r) (t_tap i r)
        simpa [route1, env0] using congrArg (fun z => w_tap i r * z) hf
      have hres_val : ∀ q : Fin e,
          vSumAdd.eval envMul (.inl (.inr (.inr (i, j, q)))) =
          w_res i q * B (col_res i q) j := by
        intro q
        rw [hvSum.1 (.inr (.inr (i, j, q)))]
        simp only [envMul, mulLayer, Sum.elim_inr, RingOp.eval, stage1Add, AddCircuit.eval_comp]
        rw [hlift.1 (.inr (.inr (.inr (.inl (i, q))))),
          hlift.1 (.inr (.inr (.inr (.inr (col_res i q, j)))))]
        rfl
      have hsplit_fin :
          (∑ idx : Fin (1 + k + e + 1),
            vSumAdd.eval envMul
              (if h0 : idx.val = 0 then .inl (.inl (i, j))
               else if h1 : idx.val = 1 then .inr j
               else if hk : idx.val - 2 < k then .inl (.inr (.inl (i, j, ⟨idx.val - 2, hk⟩)))
               else .inl (.inr (.inr (i, j, ⟨idx.val - 2 - k, by omega⟩))))) =
          u i * totalSum (fun x => B x j) +
          (∑ x : Vec5 d, v x * B x j) +
          (∑ r : Fin k, w_tap i r * sliceSum (fun x => B x j) (p_tap i r).1 (t_tap i r).1) +
          (∑ q : Fin e, w_res i q * B (col_res i q) j) := by
        let eqv : Fin ((2 + k) + e) ≃ Fin (1 + k + e + 1) := finCongr (by omega)
        rw [← Equiv.sum_comp eqv]
        rw [Fin.sum_univ_add]
        have hleft :
            (∑ idx : Fin (2 + k),
              vSumAdd.eval envMul
                (if h0 : (eqv (Fin.castAdd e idx)).val = 0 then .inl (.inl (i, j))
                 else if h1 : (eqv (Fin.castAdd e idx)).val = 1 then .inr j
                 else if hk : (eqv (Fin.castAdd e idx)).val - 2 < k then
                   .inl (.inr (.inl (i, j, ⟨(eqv (Fin.castAdd e idx)).val - 2, hk⟩)))
                 else .inl (.inr (.inr (i, j, ⟨(eqv (Fin.castAdd e idx)).val - 2 - k, by omega⟩))))) =
            u i * totalSum (fun x => B x j) +
            (∑ x : Vec5 d, v x * B x j) +
            (∑ r : Fin k, w_tap i r * sliceSum (fun x => B x j) (p_tap i r).1 (t_tap i r).1) := by
          rw [Fin.sum_univ_add]
          congr 1
          · rw [Fin.sum_univ_two]
            have h0v : (eqv (Fin.castAdd e (Fin.castAdd k 0))).val = 0 := rfl
            have h1v : (eqv (Fin.castAdd e (Fin.castAdd k 1))).val = 1 := rfl
            simp only [h0v, h1v, ↓reduceDIte, Nat.one_ne_zero, hu_val, hv_val]
          · apply Finset.sum_congr rfl
            intro r _
            have hrv : (eqv (Fin.castAdd e (Fin.natAdd 2 r))).val = 2 + r.val := rfl
            have hn0 : ¬ (2 + r.val = 0) := by omega
            have hn1 : ¬ (2 + r.val = 1) := by omega
            have hsub : (2 + r.val) - 2 = r.val := by omega
            simp only [hrv, hn0, hn1, ↓reduceDIte, hsub, r.isLt]
            exact htap_val r
        rw [hleft]
        congr 1
        apply Finset.sum_congr rfl
        intro q _
        have hqv : (eqv (Fin.natAdd (2 + k) q)).val = 2 + k + q.val := rfl
        have hn0 : ¬ (2 + k + q.val = 0) := by omega
        have hn1 : ¬ (2 + k + q.val = 1) := by omega
        have hnk : ¬ ((2 + k + q.val) - 2 < k) := by omega
        have hsub : (2 + k + q.val) - 2 - k = q.val := by omega
        simp only [hqv, hn0, hn1, hnk, ↓reduceDIte, hsub]
        exact hres_val q
      rw [hsplit_fin]
      have hpart3 :
          (∑ r : Fin k, w_tap i r * sliceSum (fun x => B x j) (p_tap i r).1 (t_tap i r).1) =
          ∑ x : Vec5 (s + 1),
            (∑ r : Fin k, if dot5 (p_tap i r).1 x = (t_tap i r).1 then w_tap i r else 0) * B x j := by
        simp only [Finset.sum_mul]
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro r _
        unfold sliceSum
        rw [Finset.mul_sum, Finset.sum_filter]
        apply Finset.sum_congr rfl
        intro x _
        by_cases h : dot5 (p_tap i r).1 x = (t_tap i r).1 <;> simp [h]
      have hpart4 :
          (∑ q : Fin e, w_res i q * B (col_res i q) j) =
          ∑ x : Vec5 (s + 1),
            (∑ q : Fin e, if x = col_res i q then w_res i q else 0) * B x j := by
        simp only [Finset.sum_mul]
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro q _
        have hite : ∀ x : Vec5 (s + 1),
            (if x = col_res i q then w_res i q else 0) * B x j =
            if x = col_res i q then w_res i q * B x j else 0 := by
          intro x
          by_cases hx : x = col_res i q <;> simp [hx]
        simp_rw [hite]
        simp
      have hv_cast : (∑ x : Vec5 d, v x * B x j) = ∑ x : Vec5 (s + 1), v x * B x j := rfl
      rw [hv_cast, hpart3, hpart4]
      simp only [Matrix.mul_apply, hybridIncidenceMatrix, Matrix.of_apply, add_mul,
        Finset.sum_add_distrib, ← Finset.mul_sum, totalSum]
    · have hl := adds_liftRightAddCircuit LeftPass
        ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
      have hm_neg :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isNeg = true)) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> exact Bool.false_ne_true
      simp [C, stage1Add, route1, vSumAdd, finalSumAdd, RingCircuit.negs, hl.2,
        (adds_projPrefixForwardCircuit s).2, AddCircuit.negs_copyAndGeneralFinSumCircuit,
        AddCircuit.negs_copyAndFinSumCircuit, hm_neg]
    · have hm_mul :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isMul = true)) =
          Finset.univ := by
        rw [Finset.filter_eq_self]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> rfl
      simp only [C, RingCircuit.muls_comp, RingCircuit.muls_ofAddCircuit, RingCircuit.muls,
        hm_mul, Finset.card_univ, MulWire, Fintype.card_sum, Fintype.card_prod,
        card_vec5_local, Fintype.card_fin, hybridMuls, orderN, d]
      ring
    · have hl := adds_liftRightAddCircuit LeftPass
        ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
      have hm_mul :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isMul = true)) =
          Finset.univ := by
        rw [Finset.filter_eq_self]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> rfl
      have hm_add :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isAdd = true)) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> exact Bool.false_ne_true
      have htot_le_pruned :
          (5 ^ (s + 1) * 5 ^ (s + 1) +
            (5 ^ (s + 1) * 5 ^ (s + 1) +
              (5 ^ (s + 1) * (5 ^ (s + 1) * k) + 5 ^ (s + 1) * (5 ^ (s + 1) * e)))) +
          (5 ^ (s + 1) * projectivePrefixForward s +
            ((5 ^ (s + 1) - 1) * 5 ^ (s + 1) +
              (1 + k + e) * (5 ^ (s + 1) * 5 ^ (s + 1)))) ≤
          prunedRadixAddsPerVec (s + 1) * 5 ^ (s + 1) +
            (5 + 2 * k + 2 * e) * (5 ^ (s + 1)) ^ 2 := by
        have h1 : 5 ^ (s + 1) * projectivePrefixForward s ≤
            prunedRadixAddsPerVec (s + 1) * 5 ^ (s + 1) := by
          rw [Nat.mul_comm]
          exact Nat.mul_le_mul_right (5 ^ (s + 1)) (projectivePrefixForward_le_pruned s).1
        have h2 : (5 ^ (s + 1) - 1) * 5 ^ (s + 1) ≤ 5 ^ (s + 1) * 5 ^ (s + 1) :=
          Nat.mul_le_mul_right (5 ^ (s + 1)) (Nat.sub_le (5 ^ (s + 1)) 1)
        have h3 :
            (5 ^ (s + 1) * 5 ^ (s + 1) +
              (5 ^ (s + 1) * 5 ^ (s + 1) +
                (5 ^ (s + 1) * (5 ^ (s + 1) * k) + 5 ^ (s + 1) * (5 ^ (s + 1) * e)))) +
            (5 ^ (s + 1) * 5 ^ (s + 1) +
              (1 + k + e) * (5 ^ (s + 1) * 5 ^ (s + 1))) ≤
            (5 + 2 * k + 2 * e) * (5 ^ (s + 1)) ^ 2 := by
          have hid :
              (5 + 2 * k + 2 * e) * (5 ^ (s + 1)) ^ 2 =
              ((5 ^ (s + 1) * 5 ^ (s + 1) +
                (5 ^ (s + 1) * 5 ^ (s + 1) +
                  (5 ^ (s + 1) * (5 ^ (s + 1) * k) + 5 ^ (s + 1) * (5 ^ (s + 1) * e)))) +
              (5 ^ (s + 1) * 5 ^ (s + 1) +
                (1 + k + e) * (5 ^ (s + 1) * 5 ^ (s + 1)))) +
              (5 ^ (s + 1)) ^ 2 := by
            ring
          omega
        omega
      simp only [RingCircuit.totalOps, C, RingCircuit.muls_comp, RingCircuit.adds_comp,
        RingCircuit.muls_ofAddCircuit, RingCircuit.adds_ofAddCircuit,
        RingCircuit.muls, RingCircuit.adds, hm_mul, hm_add, Finset.card_empty,
        stage1Add, route1, vSumAdd, finalSumAdd, AddCircuit.adds_comp, AddCircuit.adds_copyLayer,
        hl.1, AddCircuit.adds_mapOuter, (adds_projPrefixForwardCircuit s).1,
        AddCircuit.adds_copyAndGeneralFinSumCircuit, AddCircuit.adds_copyAndFinSumCircuit,
        Finset.card_univ, MulWire, Fintype.card_sum, Fintype.card_prod,
        card_vec5_local, Fintype.card_fin, hybridPrunedTotalOps, orderN, d,
        Nat.zero_add, Nat.add_zero]
      exact htot_le_pruned
    · have hl := adds_liftRightAddCircuit LeftPass
        ((projPrefixForwardCircuit s).mapOuter (Vec5 d))
      have hm_mul :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isMul = true)) =
          Finset.univ := by
        rw [Finset.filter_eq_self]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> rfl
      have hm_add :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isAdd = true)) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> exact Bool.false_ne_true
      have htot_le_pruned :
          (5 ^ (s + 1) * 5 ^ (s + 1) +
            (5 ^ (s + 1) * 5 ^ (s + 1) +
              (5 ^ (s + 1) * (5 ^ (s + 1) * k) + 5 ^ (s + 1) * (5 ^ (s + 1) * e)))) +
          (5 ^ (s + 1) * projectivePrefixForward s +
            ((5 ^ (s + 1) - 1) * 5 ^ (s + 1) +
              (1 + k + e) * (5 ^ (s + 1) * 5 ^ (s + 1)))) ≤
          prunedRadixAddsPerVec (s + 1) * 5 ^ (s + 1) +
            (5 + 2 * k + 2 * e) * (5 ^ (s + 1)) ^ 2 := by
        have h1 : 5 ^ (s + 1) * projectivePrefixForward s ≤
            prunedRadixAddsPerVec (s + 1) * 5 ^ (s + 1) := by
          rw [Nat.mul_comm]
          exact Nat.mul_le_mul_right (5 ^ (s + 1)) (projectivePrefixForward_le_pruned s).1
        have h2 : (5 ^ (s + 1) - 1) * 5 ^ (s + 1) ≤ 5 ^ (s + 1) * 5 ^ (s + 1) :=
          Nat.mul_le_mul_right (5 ^ (s + 1)) (Nat.sub_le (5 ^ (s + 1)) 1)
        have h3 :
            (5 ^ (s + 1) * 5 ^ (s + 1) +
              (5 ^ (s + 1) * 5 ^ (s + 1) +
                (5 ^ (s + 1) * (5 ^ (s + 1) * k) + 5 ^ (s + 1) * (5 ^ (s + 1) * e)))) +
            (5 ^ (s + 1) * 5 ^ (s + 1) +
              (1 + k + e) * (5 ^ (s + 1) * 5 ^ (s + 1))) ≤
            (5 + 2 * k + 2 * e) * (5 ^ (s + 1)) ^ 2 := by
          have hid :
              (5 + 2 * k + 2 * e) * (5 ^ (s + 1)) ^ 2 =
              ((5 ^ (s + 1) * 5 ^ (s + 1) +
                (5 ^ (s + 1) * 5 ^ (s + 1) +
                  (5 ^ (s + 1) * (5 ^ (s + 1) * k) + 5 ^ (s + 1) * (5 ^ (s + 1) * e)))) +
              (5 ^ (s + 1) * 5 ^ (s + 1) +
                (1 + k + e) * (5 ^ (s + 1) * 5 ^ (s + 1)))) +
              (5 ^ (s + 1)) ^ 2 := by
            ring
          omega
        omega
      have hle1 : C.totalOps ≤ hybridPrunedTotalOps (s + 1) k e := by
        simp only [RingCircuit.totalOps, C, RingCircuit.muls_comp, RingCircuit.adds_comp,
          RingCircuit.muls_ofAddCircuit, RingCircuit.adds_ofAddCircuit,
          RingCircuit.muls, RingCircuit.adds, hm_mul, hm_add, Finset.card_empty,
          stage1Add, route1, vSumAdd, finalSumAdd, AddCircuit.adds_comp, AddCircuit.adds_copyLayer,
          hl.1, AddCircuit.adds_mapOuter, (adds_projPrefixForwardCircuit s).1,
          AddCircuit.adds_copyAndGeneralFinSumCircuit, AddCircuit.adds_copyAndFinSumCircuit,
          Finset.card_univ, MulWire, Fintype.card_sum, Fintype.card_prod,
          card_vec5_local, Fintype.card_fin, hybridPrunedTotalOps, orderN, d,
          Nat.zero_add, Nat.add_zero]
        exact htot_le_pruned
      exact le_trans hle1 (hybridPrunedTotalOps_le_hybridTotalOps (s + 1) k e)
    · have hm_mul :
          ((Finset.univ : Finset MulWire).filter (fun mw => (mulLayer mw).isMul = true)) =
          Finset.univ := by
        rw [Finset.filter_eq_self]
        intro mw _
        rcases mw with _ | (_ | (_ | _)) <;> rfl
      have hcm : C.muls = hybridMuls (s + 1) k e := by
        simp only [C, RingCircuit.muls_comp, RingCircuit.muls_ofAddCircuit, RingCircuit.muls,
          hm_mul, Finset.card_univ, MulWire, Fintype.card_sum, Fintype.card_prod,
          card_vec5_local, Fintype.card_fin, hybridMuls, orderN, d]
        ring
      rw [hcm]
      intro hs5 hke
      rw [hs5]
      unfold hybridMuls
      have hle4 : 2 * ((2 + k + e) * (orderN 6) ^ 2) ≤ 2 * (4 * (orderN 6) ^ 2) := by
        have h1 : 2 + k + e ≤ 4 := by omega
        exact Nat.mul_le_mul_left 2 (Nat.mul_le_mul_right ((orderN 6) ^ 2) h1)
      exact lt_of_le_of_lt (Nat.pow_le_pow_left hle4 4) (sub225_half_gate_bound_d6_4tap).1
  refine ⟨hbuild, ?_⟩
  obtain ⟨d₀, hd₀⟩ := hybrid_total_ops_eventually_below_half_n225 k e
  refine ⟨d₀, ?_⟩
  intro s hs p_tap t_tap col_res
  obtain ⟨C, heval, _, _, _, htot_le, _⟩ := hbuild s p_tap t_tap col_res
  refine ⟨C, heval, ?_⟩
  have hlt := (hd₀ (s + 1) (by omega)).1
  exact lt_of_le_of_lt (Nat.pow_le_pow_left (Nat.mul_le_mul_left 2 htot_le) 4) hlt

/-- Input wire bundle `(A₀, B₀, C₀, U, V, S, T)` for one generic-base rank-`(r, s)` continued update. -/
abbrev ContinuedUpdateIn (N r s : ℕ) :=
  (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕
  (Fin N × Fin r) ⊕ (Fin N × Fin r) ⊕ (Fin N × Fin s) ⊕ (Fin N × Fin s)

/-- Output wire bundle `(A', B', C')` of refreshed dense factors and updated dense product. -/
abbrev ContinuedUpdateOut (N : ℕ) :=
  (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N)

/-- **Counted Uniform `RingCircuit` for Online Generic-Base Two-Sided Continued Matrix Updates
Below `(1/2) Q N^(9/4)` (`counted_refreshed_continued_update_ringCircuit_sub225`):**
1. For every order `N` and update ranks `(r, s)`, there exist uniform algebraic circuits
   `C_base : RingCircuit ((Fin N × Fin N) ⊕ (Fin N × Fin N)) (Fin N × Fin N)` (`C_base.muls = N^3`,
   computing `A₀ * B₀`) and `C_upd : RingCircuit (ContinuedUpdateIn N r s) (ContinuedUpdateOut N)`
   (`C_upd.muls = 3 * (r + s) * N^2`, `C_upd.negs = 0`) that output the refreshed dense factors
   `A' = A₀ + U * V^T`, `B' = B₀ + S * T^T`, and the exact updated product
   `C' = (A₀ + U * V^T) * (B₀ + S * T^T)` over every `[CommRing R]` whenever `C₀ = A₀ * B₀`.
2. Across any `Q`-step variable-rank stream `(r_step, s_step : Fin Q → ℕ)` with `1 ≤ N`,
   `9^4 * N^3 ≤ Q^4` (`Q ≥ 9 N^(3/4)`), and `(8 * ∑ q : Fin Q, (r_step q + s_step q))^4 ≤ Q^4 * N`
   (mean rank `r̄ + s̄ ≤ N^(1/4) / 8`), the setup-inclusive total circuit multiplications satisfy
   `(2 * (C_base.muls + ∑ q : Fin Q, (C_upd (r_step q) (s_step q)).muls))^4 < Q^4 * N^9`. -/
theorem counted_refreshed_continued_update_ringCircuit_sub225 :
    (∀ N : ℕ,
      ∃ C_base : RingCircuit ((Fin N × Fin N) ⊕ (Fin N × Fin N)) (Fin N × Fin N),
        (∀ {R : Type} [CommRing R] (A₀ B₀ : Matrix (Fin N) (Fin N) R) (i j : Fin N),
          C_base.eval (Sum.elim (fun ik => A₀ ik.1 ik.2) (fun kj => B₀ kj.1 kj.2)) (i, j) =
            (A₀ * B₀) i j) ∧
        C_base.muls = N ^ 3) ∧
    (∀ N r s : ℕ,
      ∃ C_upd : RingCircuit (ContinuedUpdateIn N r s) (ContinuedUpdateOut N),
        (∀ {R : Type} [CommRing R]
           (A₀ B₀ C₀ : Matrix (Fin N) (Fin N) R)
           (U V : Matrix (Fin N) (Fin r) R)
           (S T : Matrix (Fin N) (Fin s) R),
          C₀ = A₀ * B₀ →
          let env := Sum.elim (fun ij => A₀ ij.1 ij.2)
            (Sum.elim (fun ij => B₀ ij.1 ij.2)
              (Sum.elim (fun ij => C₀ ij.1 ij.2)
                (Sum.elim (fun ia => U ia.1 ia.2)
                  (Sum.elim (fun ka => V ka.1 ka.2)
                    (Sum.elim (fun kb => S kb.1 kb.2) (fun jb => T jb.1 jb.2))))))
          (∀ i j : Fin N, C_upd.eval env (.inl (i, j)) = (A₀ + U * V.transpose) i j) ∧
          (∀ i j : Fin N, C_upd.eval env (.inr (.inl (i, j))) = (B₀ + S * T.transpose) i j) ∧
          (∀ i j : Fin N,
            C_upd.eval env (.inr (.inr (i, j))) =
              ((A₀ + U * V.transpose) * (B₀ + S * T.transpose)) i j)) ∧
        C_upd.negs = 0 ∧
        C_upd.muls = 3 * (r + s) * N ^ 2) ∧
    (∀ (N Q : ℕ) (r_step s_step : Fin Q → ℕ),
      1 ≤ N →
      9 ^ 4 * N ^ 3 ≤ Q ^ 4 →
      (8 * ∑ q : Fin Q, (r_step q + s_step q)) ^ 4 ≤ Q ^ 4 * N →
      (2 * (N ^ 3 + ∑ q : Fin Q, 3 * (r_step q + s_step q) * N ^ 2)) ^ 4 < Q ^ 4 * N ^ 9) := by
  refine ⟨?_, ?_, ?_⟩
  · intro N
    let mulBase : (Fin N × Fin N × Fin N) → RingOp ((Fin N × Fin N) ⊕ (Fin N × Fin N)) :=
      fun ikj => .mul (.inl (ikj.1, ikj.2.1)) (.inr (ikj.2.1, ikj.2.2))
    let sumBase : AddCircuit (Fin N × Fin N × Fin N) (Fin N × Fin N) :=
      (AddCircuit.copyAndGeneralFinSumCircuit N
        (C_out := Empty) (S_out := Fin N × Fin N)
        Empty.elim (fun ij k => (ij.1, k, ij.2))).comp
      (AddCircuit.copyLayer Sum.inr)
    let C_base : RingCircuit ((Fin N × Fin N) ⊕ (Fin N × Fin N)) (Fin N × Fin N) :=
      .step inferInstance mulBase (RingCircuit.ofAddCircuit sumBase)
    refine ⟨C_base, ?_, ?_⟩
    · intro R _ A₀ B₀ i j
      have hs := AddCircuit.eval_copyAndGeneralFinSumCircuit N
        (C_out := Empty) (S_out := Fin N × Fin N)
        Empty.elim (fun ij k => (ij.1, k, ij.2))
        (fun ikj => (mulBase ikj).eval (Sum.elim (fun ik => A₀ ik.1 ik.2) (fun kj => B₀ kj.1 kj.2)))
      simp only [C_base, RingCircuit.eval, RingCircuit.eval_ofAddCircuit,
        sumBase, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
      rw [hs.2 (i, j)]
      simp [mulBase, RingOp.eval, Matrix.mul_apply]
    · have hm :
          ((Finset.univ : Finset (Fin N × Fin N × Fin N)).filter
            (fun ikj => (mulBase ikj).isMul = true)) = Finset.univ := by
        rw [Finset.filter_eq_self]
        intro ikj _
        rfl
      simp only [C_base, RingCircuit.muls, RingCircuit.muls_ofAddCircuit, hm,
        Finset.card_univ, Fintype.card_prod, Fintype.card_fin]
      ring
  · intro N r s
    -- Stage 1 Mul: V^T * B₀ (r * N^2) and U * V^T (r * N^2), plus pass-through A₀, B₀, C₀, U, S, T
    let Pass1 :=
      (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕
      (Fin N × Fin r) ⊕ (Fin N × Fin s) ⊕ (Fin N × Fin s)
    let Mul1 := Pass1 ⊕ (Fin r × Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r)
    let layer1 : Mul1 → RingOp (ContinuedUpdateIn N r s) :=
      Sum.elim
        (Sum.elim (fun ij => .copy (.inl ij))
          (Sum.elim (fun ij => .copy (.inr (.inl ij)))
            (Sum.elim (fun ij => .copy (.inr (.inr (.inl ij))))
              (Sum.elim (fun ia => .copy (.inr (.inr (.inr (.inl ia)))))
                (Sum.elim (fun kb => .copy (.inr (.inr (.inr (.inr (.inr (.inl kb)))))))
                  (fun jb => .copy (.inr (.inr (.inr (.inr (.inr (.inr jb))))))))))))
        (Sum.elim
          (fun akj => .mul (.inr (.inr (.inr (.inr (.inl (akj.2.1, akj.1))))))
            (.inr (.inl (akj.2.1, akj.2.2))))
          (fun ika => .mul (.inr (.inr (.inr (.inl (ika.1, ika.2.2)))))
            (.inr (.inr (.inr (.inr (.inl (ika.2.1, ika.2.2))))))))
    -- Stage 1 Add: compute Z (Fin r × Fin N) and A' (Fin N × Fin N), passing B₀, C₀, U, S, T
    let Rest1 :=
      (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕
      (Fin N × Fin r) ⊕ (Fin N × Fin s) ⊕ (Fin N × Fin s)
    let zSumAdd : AddCircuit Mul1 ((Rest1 ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r)) ⊕ (Fin r × Fin N)) :=
      AddCircuit.copyAndGeneralFinSumCircuit N
        (C_out := Rest1 ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r))
        (S_out := Fin r × Fin N)
        (Sum.elim
          (Sum.elim (fun ij => .inl (.inr (.inl ij)))
            (Sum.elim (fun ij => .inl (.inr (.inr (.inl ij))))
              (Sum.elim (fun ia => .inl (.inr (.inr (.inr (.inl ia)))))
                (Sum.elim (fun kb => .inl (.inr (.inr (.inr (.inr (.inl kb))))))
                  (fun jb => .inl (.inr (.inr (.inr (.inr (.inr jb))))))))))
          (Sum.elim (fun ik => .inl (.inl ik)) (fun ika => .inr (.inr ika))))
        (fun aj k => .inr (.inl (aj.1, k, aj.2)))
    let aPrimeAdd :
        AddCircuit ((Rest1 ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r)) ⊕ (Fin r × Fin N))
          ((Rest1 ⊕ (Fin r × Fin N)) ⊕ (Fin N × Fin N)) :=
      AddCircuit.copyAndFinSumCircuit r
        (C_out := Rest1 ⊕ (Fin r × Fin N))
        (S_out := Fin N × Fin N)
        (Sum.elim (fun w => .inl (.inl w)) (fun aj => .inr aj))
        (fun ik idx =>
          if h0 : idx.val = 0 then .inl (.inr (.inl ik))
          else .inl (.inr (.inr (ik.1, ik.2, ⟨idx.val - 1, by omega⟩))))
    -- Stage 2 Mul: U * Z (r * N^2), A' * S (s * N^2), S * T^T (s * N^2), pass A', B₀, C₀, T
    let Pass2 := (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin s)
    let Mul2 := Pass2 ⊕ (Fin N × Fin N × Fin r) ⊕ (Fin N × Fin N × Fin s) ⊕ (Fin N × Fin N × Fin s)
    let layer2 : Mul2 → RingOp ((Rest1 ⊕ (Fin r × Fin N)) ⊕ (Fin N × Fin N)) :=
      Sum.elim
        (Sum.elim (fun ik => .copy (.inr ik))
          (Sum.elim (fun ij => .copy (.inl (.inl (.inl ij))))
            (Sum.elim (fun ij => .copy (.inl (.inl (.inr (.inl ij)))))
              (fun jb => .copy (.inl (.inl (.inr (.inr (.inr (.inr jb))))))))))
        (Sum.elim
          (fun ija => .mul (.inl (.inl (.inr (.inr (.inl (ija.1, ija.2.2))))))
            (.inl (.inr (ija.2.2, ija.2.1))))
          (Sum.elim
            (fun ikb => .mul (.inr (ikb.1, ikb.2.1))
              (.inl (.inl (.inr (.inr (.inr (.inl (ikb.2.1, ikb.2.2))))))))
            (fun ijb => .mul (.inl (.inl (.inr (.inr (.inr (.inl (ijb.1, ijb.2.2)))))))
              (.inl (.inl (.inr (.inr (.inr (.inr (ijb.2.1, ijb.2.2))))))))))
    -- Stage 2 Add: compute W = A' * S (Fin N × Fin s) and B' = B₀ + S * T^T (Fin N × Fin N)
    let Keep2 :=
      (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin s) ⊕
      (Fin N × Fin N × Fin r) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N × Fin s)
    let wSumAdd : AddCircuit Mul2 (Keep2 ⊕ (Fin N × Fin s)) :=
      AddCircuit.copyAndGeneralFinSumCircuit N
        (C_out := Keep2) (S_out := Fin N × Fin s)
        (Sum.elim (fun ik => .inl (.inl ik))
          (Sum.elim (fun ij => .inl (.inr (.inr (.inl ij))))
            (Sum.elim (fun jb => .inl (.inr (.inr (.inr jb))))
              (Sum.elim (fun ija => .inr (.inl ija))
                (Sum.elim (fun ij => .inl (.inr (.inl ij)))
                  (fun ijb => .inr (.inr (.inr ijb))))))))
        (fun ib k => .inr (.inr (.inl (ib.1, k, ib.2))))
    let Keep2B :=
      (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin s) ⊕
      (Fin N × Fin N × Fin r) ⊕ (Fin N × Fin s)
    let bPrimeAdd : AddCircuit (Keep2 ⊕ (Fin N × Fin s)) (Keep2B ⊕ (Fin N × Fin N)) :=
      AddCircuit.copyAndFinSumCircuit s
        (C_out := Keep2B) (S_out := Fin N × Fin N)
        (Sum.elim (fun ik => .inl (.inl ik))
          (Sum.elim (fun ij => .inl (.inr (.inl ij)))
            (Sum.elim (fun jb => .inl (.inr (.inr (.inl jb))))
              (Sum.elim (fun ija => .inl (.inr (.inr (.inr (.inl ija)))))
                (fun ib => .inr ib)))))
        (fun ij idx =>
          if h0 : idx.val = 0 then .inl (.inr (.inr (.inr (.inr (.inl ij)))))
          else .inl (.inr (.inr (.inr (.inr (.inr (ij.1, ij.2, ⟨idx.val - 1, by omega⟩)))))))
    -- Stage 3 Mul: W * T^T (s * N^2), passing A', B', C₀, U*Z
    let Pass3 :=
      (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r)
    let Mul3 := Pass3 ⊕ (Fin N × Fin N × Fin s)
    let layer3 : Mul3 → RingOp (Keep2B ⊕ (Fin N × Fin N)) :=
      Sum.elim
        (Sum.elim (fun ik => .copy (.inl (.inl ik)))
          (Sum.elim (fun ij => .copy (.inr ij))
            (Sum.elim (fun ij => .copy (.inl (.inr (.inl ij))))
              (fun ija => .copy (.inl (.inr (.inr (.inr (.inl ija)))))))))
        (fun ijb => .mul (.inl (.inr (.inr (.inr (.inr (ijb.1, ijb.2.2))))))
          (.inl (.inr (.inr (.inl (ijb.2.1, ijb.2.2))))))
    -- Stage 3 Add: C' = C₀ + ∑_a (U_ia * Z_aj) + ∑_b (W_ib * T_jb), passing A' and B'
    let cPrimeAdd : AddCircuit Mul3 (((Fin N × Fin N) ⊕ (Fin N × Fin N)) ⊕ (Fin N × Fin N)) :=
      AddCircuit.copyAndFinSumCircuit (r + s)
        (C_out := (Fin N × Fin N) ⊕ (Fin N × Fin N))
        (S_out := Fin N × Fin N)
        (Sum.elim (fun ik => .inl (.inl ik)) (fun ij => .inl (.inr (.inl ij))))
        (fun ij idx =>
          if h0 : idx.val = 0 then .inl (.inr (.inr (.inl ij)))
          else if hr : idx.val - 1 < r then
            .inl (.inr (.inr (.inr (ij.1, ij.2, ⟨idx.val - 1, hr⟩))))
          else .inr (ij.1, ij.2, ⟨idx.val - 1 - r, by omega⟩))
    let routeFinal : AddCircuit (((Fin N × Fin N) ⊕ (Fin N × Fin N)) ⊕ (Fin N × Fin N))
        (ContinuedUpdateOut N) :=
      AddCircuit.copyLayer
        (Sum.elim (fun ij => .inl (.inl ij))
          (Sum.elim (fun ij => .inl (.inr ij)) (fun ij => .inr ij)))
    let C_upd : RingCircuit (ContinuedUpdateIn N r s) (ContinuedUpdateOut N) :=
      .step inferInstance layer1
        ((RingCircuit.ofAddCircuit (zSumAdd.comp aPrimeAdd)).comp
          (.step inferInstance layer2
            ((RingCircuit.ofAddCircuit (wSumAdd.comp bPrimeAdd)).comp
              (.step inferInstance layer3
                (RingCircuit.ofAddCircuit (cPrimeAdd.comp routeFinal))))))
    refine ⟨C_upd, ?_, ?_, ?_⟩
    · intro R _ A₀ B₀ C₀ U V S T hC₀
      dsimp only
      let env : ContinuedUpdateIn N r s → R :=
        Sum.elim (fun ij => A₀ ij.1 ij.2)
          (Sum.elim (fun ij => B₀ ij.1 ij.2)
            (Sum.elim (fun ij => C₀ ij.1 ij.2)
              (Sum.elim (fun ia => U ia.1 ia.2)
                (Sum.elim (fun ka => V ka.1 ka.2)
                  (Sum.elim (fun kb => S kb.1 kb.2) (fun jb => T jb.1 jb.2))))))
      let e1 : Mul1 → R := fun w => (layer1 w).eval env
      have hz := AddCircuit.eval_copyAndGeneralFinSumCircuit N
        (C_out := Rest1 ⊕ (Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r))
        (S_out := Fin r × Fin N)
        (Sum.elim
          (Sum.elim (fun ij => .inl (.inr (.inl ij)))
            (Sum.elim (fun ij => .inl (.inr (.inr (.inl ij))))
              (Sum.elim (fun ia => .inl (.inr (.inr (.inr (.inl ia)))))
                (Sum.elim (fun kb => .inl (.inr (.inr (.inr (.inr (.inl kb))))))
                  (fun jb => .inl (.inr (.inr (.inr (.inr (.inr jb))))))))))
          (Sum.elim (fun ik => .inl (.inl ik)) (fun ika => .inr (.inr ika))))
        (fun aj k => .inr (.inl (aj.1, k, aj.2)))
        e1
      let ez := zSumAdd.eval e1
      have haP := AddCircuit.eval_copyAndFinSumCircuit r
        (C_out := Rest1 ⊕ (Fin r × Fin N))
        (S_out := Fin N × Fin N)
        (Sum.elim (fun w => .inl (.inl w)) (fun aj => .inr aj))
        (fun ik idx =>
          if h0 : idx.val = 0 then .inl (.inr (.inl ik))
          else .inl (.inr (.inr (ik.1, ik.2, ⟨idx.val - 1, by omega⟩))))
        ez
      let ea := aPrimeAdd.eval ez
      have hZ_val : ∀ (a : Fin r) (j : Fin N),
          ea (.inl (.inr (a, j))) = (V.transpose * B₀) a j := by
        intro a j
        dsimp only [ea]
        rw [haP.1 (.inr (a, j)), Sum.elim_inr]
        dsimp only [ez]
        rw [hz.2 (a, j)]
        simp [e1, layer1, env, RingOp.eval, Matrix.mul_apply, Matrix.transpose_apply]
      have hA_val : ∀ i k : Fin N,
          ea (.inr (i, k)) = (A₀ + U * V.transpose) i k := by
        intro i k
        dsimp only [ea]
        rw [haP.2 (i, k), Fin.sum_univ_succ]
        have h0 : ez (.inl (.inr (.inl (i, k)))) = A₀ i k := by
          dsimp only [ez]
          rw [hz.1 (.inr (.inl (i, k)))]; rfl
        have hsucc : ∀ a : Fin r,
            ez (.inl (.inr (.inr (i, k, a)))) = U i a * V k a := by
          intro a
          dsimp only [ez]
          rw [hz.1 (.inr (.inr (i, k, a)))]; rfl
        simp only [Fin.val_zero, ↓reduceDIte, Fin.val_succ, Nat.succ_ne_zero,
          Nat.add_sub_cancel, Fin.eta, h0, hsucc, Matrix.add_apply,
          Matrix.mul_apply, Matrix.transpose_apply]
      let e2 : Mul2 → R := fun w => (layer2 w).eval ea
      have hw := AddCircuit.eval_copyAndGeneralFinSumCircuit N
        (C_out := Keep2) (S_out := Fin N × Fin s)
        (Sum.elim (fun ik => .inl (.inl ik))
          (Sum.elim (fun ij => .inl (.inr (.inr (.inl ij))))
            (Sum.elim (fun jb => .inl (.inr (.inr (.inr jb))))
              (Sum.elim (fun ija => .inr (.inl ija))
                (Sum.elim (fun ij => .inl (.inr (.inl ij)))
                  (fun ijb => .inr (.inr (.inr ijb))))))))
        (fun ib k => .inr (.inr (.inl (ib.1, k, ib.2))))
        e2
      let ew := wSumAdd.eval e2
      have hbP := AddCircuit.eval_copyAndFinSumCircuit s
        (C_out := Keep2B) (S_out := Fin N × Fin N)
        (Sum.elim (fun ik => .inl (.inl ik))
          (Sum.elim (fun ij => .inl (.inr (.inl ij)))
            (Sum.elim (fun jb => .inl (.inr (.inr (.inl jb))))
              (Sum.elim (fun ija => .inl (.inr (.inr (.inr (.inl ija)))))
                (fun ib => .inr ib)))))
        (fun ij idx =>
          if h0 : idx.val = 0 then .inl (.inr (.inr (.inr (.inr (.inl ij)))))
          else .inl (.inr (.inr (.inr (.inr (.inr (ij.1, ij.2, ⟨idx.val - 1, by omega⟩)))))))
        ew
      let eb := bPrimeAdd.eval ew
      have hW_val : ∀ (i : Fin N) (b : Fin s),
          eb (.inl (.inr (.inr (.inr (.inr (i, b)))))) = ((A₀ + U * V.transpose) * S) i b := by
        intro i b
        dsimp only [eb]
        rw [hbP.1 (.inr (.inr (.inr (.inr (i, b)))))]
        simp only [Sum.elim_inr]
        dsimp only [ew]
        rw [hw.2 (i, b)]
        have hk : ∀ k : Fin N,
            e2 (.inr (.inr (.inl (i, k, b)))) = (A₀ + U * V.transpose) i k * S k b := by
          intro k
          simp only [e2, layer2, Sum.elim_inr, Sum.elim_inl, RingOp.eval, hA_val]
          dsimp only [ea]
          rw [haP.1 (.inl (.inr (.inr (.inr (.inl (k, b)))))), Sum.elim_inl]
          dsimp only [ez]
          rw [hz.1 (.inl (.inr (.inr (.inr (.inl (k, b))))))]
          rfl
        simp_rw [hk, Matrix.mul_apply]
      have hB_val : ∀ i j : Fin N,
          eb (.inr (i, j)) = (B₀ + S * T.transpose) i j := by
        intro i j
        dsimp only [eb]
        rw [hbP.2 (i, j), Fin.sum_univ_succ]
        have h0 : ew (.inl (.inr (.inr (.inr (.inr (.inl (i, j))))))) = B₀ i j := by
          dsimp only [ew]
          rw [hw.1 (.inr (.inr (.inr (.inr (.inl (i, j))))))]; simp only [e2, layer2, Sum.elim_inl,
            Sum.elim_inr, RingOp.eval]
          dsimp only [ea]
          rw [haP.1 (.inl (.inl (i, j))), Sum.elim_inl]
          dsimp only [ez]
          rw [hz.1 (.inl (.inl (i, j)))]; rfl
        have hsucc : ∀ b : Fin s,
            ew (.inl (.inr (.inr (.inr (.inr (.inr (i, j, b))))))) = S i b * T j b := by
          intro b
          dsimp only [ew]
          rw [hw.1 (.inr (.inr (.inr (.inr (.inr (i, j, b))))))]; simp only [e2, layer2, Sum.elim_inr,
            RingOp.eval]
          dsimp only [ea]
          rw [haP.1 (.inl (.inr (.inr (.inr (.inl (i, b)))))),
            haP.1 (.inl (.inr (.inr (.inr (.inr (j, b)))))),
            Sum.elim_inl, Sum.elim_inl]
          dsimp only [ez]
          rw [hz.1 (.inl (.inr (.inr (.inr (.inl (i, b)))))),
            hz.1 (.inl (.inr (.inr (.inr (.inr (j, b))))))]
          rfl
        simp only [Fin.val_zero, ↓reduceDIte, Fin.val_succ, Nat.succ_ne_zero,
          Nat.add_sub_cancel, Fin.eta, h0, hsucc, Matrix.add_apply,
          Matrix.mul_apply, Matrix.transpose_apply]
      let e3 : Mul3 → R := fun w => (layer3 w).eval eb
      have hcP := AddCircuit.eval_copyAndFinSumCircuit (r + s)
        (C_out := (Fin N × Fin N) ⊕ (Fin N × Fin N))
        (S_out := Fin N × Fin N)
        (Sum.elim (fun ik => .inl (.inl ik)) (fun ij => .inl (.inr (.inl ij))))
        (fun ij idx =>
          if h0 : idx.val = 0 then .inl (.inr (.inr (.inl ij)))
          else if hr : idx.val - 1 < r then
            .inl (.inr (.inr (.inr (ij.1, ij.2, ⟨idx.val - 1, hr⟩))))
          else .inr (ij.1, ij.2, ⟨idx.val - 1 - r, by omega⟩))
        e3
      have hC_eval : ∀ out : ContinuedUpdateOut N,
          C_upd.eval env out = routeFinal.eval (cPrimeAdd.eval e3) out := by
        intro out
        simp only [C_upd, RingCircuit.eval, RingCircuit.eval_comp, RingCircuit.eval_ofAddCircuit,
          AddCircuit.eval_comp]
        rfl
      have hA_out : ∀ i j : Fin N, C_upd.eval env (.inl (i, j)) = (A₀ + U * V.transpose) i j := by
        intro i j
        rw [hC_eval (.inl (i, j))]
        simp only [routeFinal, AddCircuit.eval_copyLayer, Sum.elim_inl]
        rw [hcP.1 (.inl (i, j)), Sum.elim_inl]
        simp only [e3, layer3, Sum.elim_inl, RingOp.eval]
        dsimp only [eb]
        rw [hbP.1 (.inl (i, j)), Sum.elim_inl]
        dsimp only [ew]
        rw [hw.1 (.inl (i, j)), Sum.elim_inl]
        simpa [e2, layer2, RingOp.eval] using hA_val i j
      have hB_out : ∀ i j : Fin N,
          C_upd.eval env (.inr (.inl (i, j))) = (B₀ + S * T.transpose) i j := by
        intro i j
        rw [hC_eval (.inr (.inl (i, j)))]
        simp only [routeFinal, AddCircuit.eval_copyLayer, Sum.elim_inr, Sum.elim_inl]
        rw [hcP.1 (.inr (i, j)), Sum.elim_inr]
        simpa [e3, layer3, RingOp.eval] using hB_val i j
      refine ⟨hA_out, hB_out, ?_⟩
      intro i j
      rw [hC_eval (.inr (.inr (i, j)))]
      simp only [routeFinal, AddCircuit.eval_copyLayer, Sum.elim_inr]
      rw [hcP.2 (i, j)]
      have hC0_e3 : e3 (.inl (.inr (.inr (.inl (i, j))))) = C₀ i j := by
        simp only [e3, layer3, Sum.elim_inl, Sum.elim_inr, RingOp.eval]
        dsimp only [eb]
        rw [hbP.1 (.inr (.inl (i, j))), Sum.elim_inr, Sum.elim_inl]
        dsimp only [ew]
        rw [hw.1 (.inr (.inl (i, j))), Sum.elim_inr, Sum.elim_inl]
        simp only [e2, layer2, Sum.elim_inl, Sum.elim_inr, RingOp.eval]
        dsimp only [ea]
        rw [haP.1 (.inl (.inr (.inl (i, j)))), Sum.elim_inl]
        dsimp only [ez]
        rw [hz.1 (.inl (.inr (.inl (i, j))))]
        rfl
      have hUZ_e3 : ∀ a : Fin r,
          e3 (.inl (.inr (.inr (.inr (i, j, a))))) = U i a * (V.transpose * B₀) a j := by
        intro a
        simp only [e3, layer3, Sum.elim_inl, Sum.elim_inr, RingOp.eval]
        dsimp only [eb]
        rw [hbP.1 (.inr (.inr (.inr (.inl (i, j, a))))), Sum.elim_inr, Sum.elim_inr, Sum.elim_inr,
          Sum.elim_inl]
        dsimp only [ew]
        rw [hw.1 (.inr (.inr (.inr (.inl (i, j, a))))), Sum.elim_inr]
        simp only [e2, layer2, Sum.elim_inr, Sum.elim_inl, RingOp.eval, hZ_val]
        dsimp only [ea]
        rw [haP.1 (.inl (.inr (.inr (.inl (i, a))))), Sum.elim_inl]
        dsimp only [ez]
        rw [hz.1 (.inl (.inr (.inr (.inl (i, a)))))]
        rfl
      have hWT_e3 : ∀ b : Fin s,
          e3 (.inr (i, j, b)) = ((A₀ + U * V.transpose) * S) i b * T j b := by
        intro b
        simp only [e3, layer3, Sum.elim_inr, RingOp.eval, hW_val]
        dsimp only [eb]
        rw [hbP.1 (.inr (.inr (.inl (j, b)))), Sum.elim_inr, Sum.elim_inr, Sum.elim_inl]
        dsimp only [ew]
        rw [hw.1 (.inr (.inr (.inl (j, b)))), Sum.elim_inr]
        simp only [e2, layer2, Sum.elim_inl, Sum.elim_inr, RingOp.eval]
        dsimp only [ea]
        rw [haP.1 (.inl (.inr (.inr (.inr (.inr (j, b)))))), Sum.elim_inl]
        dsimp only [ez]
        rw [hz.1 (.inl (.inr (.inr (.inr (.inr (j, b))))))]
        rfl
      let eqv : Fin ((r + 1) + s) ≃ Fin (r + s + 1) := finCongr (by omega)
      rw [← Equiv.sum_comp eqv, Fin.sum_univ_add, Fin.sum_univ_succ]
      have hv0 : (eqv (Fin.castAdd s 0)).val = 0 := rfl
      have hvr : ∀ a : Fin r, (eqv (Fin.castAdd s a.succ)).val = a.val + 1 := fun _ => rfl
      have hvs : ∀ b : Fin s, (eqv (Fin.natAdd (r + 1) b)).val = (r + 1) + b.val := fun _ => rfl
      have hsum_r :
          (∑ a : Fin r,
            e3 (if h0 : (eqv (Fin.castAdd s a.succ)).val = 0 then .inl (.inr (.inr (.inl (i, j))))
                else if hr : (eqv (Fin.castAdd s a.succ)).val - 1 < r then
                  .inl (.inr (.inr (.inr (i, j, ⟨(eqv (Fin.castAdd s a.succ)).val - 1, hr⟩))))
                else .inr (i, j, ⟨(eqv (Fin.castAdd s a.succ)).val - 1 - r, by omega⟩))) =
          (U * (V.transpose * B₀)) i j := by
        rw [Matrix.mul_apply]
        apply Finset.sum_congr rfl
        intro a _
        have hn0 : ¬ (a.val + 1 = 0) := by omega
        have hsub : (a.val + 1) - 1 = a.val := by omega
        simp only [hvr a, hn0, ↓reduceDIte, hsub, a.isLt]
        exact hUZ_e3 a
      have hsum_s :
          (∑ b : Fin s,
            e3 (if h0 : (eqv (Fin.natAdd (r + 1) b)).val = 0 then .inl (.inr (.inr (.inl (i, j))))
                else if hr : (eqv (Fin.natAdd (r + 1) b)).val - 1 < r then
                  .inl (.inr (.inr (.inr (i, j, ⟨(eqv (Fin.natAdd (r + 1) b)).val - 1, hr⟩))))
                else .inr (i, j, ⟨(eqv (Fin.natAdd (r + 1) b)).val - 1 - r, by omega⟩))) =
          (((A₀ + U * V.transpose) * S) * T.transpose) i j := by
        rw [Matrix.mul_apply]
        apply Finset.sum_congr rfl
        intro b _
        have hn0 : ¬ ((r + 1) + b.val = 0) := by omega
        have hnr : ¬ (((r + 1) + b.val) - 1 < r) := by omega
        have hsub : ((r + 1) + b.val) - 1 - r = b.val := by omega
        simp only [hvs b, hn0, hnr, ↓reduceDIte, hsub, Matrix.transpose_apply]
        exact hWT_e3 b
      simp only [hv0, ↓reduceDIte, hC0_e3, hsum_r, hsum_s, hC₀]
      have href := congrFun (congrFun
        (refreshed_factor_continued_product_exact A₀ U V B₀ S T) i) j
      simpa only [Matrix.add_apply] using href
    · have hn1 : ((Finset.univ : Finset Mul1).filter (fun w => (layer1 w).isNeg = true)) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro w _
        rcases w with (_ | (_ | (_ | (_ | (_ | _))))) | (_ | _) <;> exact Bool.false_ne_true
      have hn2 : ((Finset.univ : Finset Mul2).filter (fun w => (layer2 w).isNeg = true)) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro w _
        rcases w with (_ | (_ | (_ | _))) | (_ | (_ | _)) <;> exact Bool.false_ne_true
      have hn3 : ((Finset.univ : Finset Mul3).filter (fun w => (layer3 w).isNeg = true)) = ∅ := by
        rw [Finset.filter_eq_empty_iff]
        intro w _
        rcases w with (_ | (_ | (_ | _))) | _ <;> exact Bool.false_ne_true
      simp [C_upd, zSumAdd, aPrimeAdd, wSumAdd, bPrimeAdd, cPrimeAdd, routeFinal,
        RingCircuit.negs, AddCircuit.negs_copyAndGeneralFinSumCircuit,
        AddCircuit.negs_copyAndFinSumCircuit, hn1, hn2, hn3]
    · have hm1 :
          ((Finset.univ : Finset Mul1).filter (fun w => (layer1 w).isMul = true)).card =
          r * N ^ 2 + r * N ^ 2 := by
        have hmap :
            ((Finset.univ : Finset Mul1).filter (fun w => (layer1 w).isMul = true)) =
            (Finset.univ : Finset ((Fin r × Fin N × Fin N) ⊕ (Fin N × Fin N × Fin r))).map
              ⟨Sum.inr, Sum.inr_injective⟩ := by
          ext w
          rw [Finset.mem_filter, Finset.mem_map]
          rcases w with (_ | (_ | (_ | (_ | (_ | _))))) | (_ | _) <;>
            simp [layer1, RingOp.isMul]
        rw [hmap, Finset.card_map, Finset.card_univ, Fintype.card_sum,
          Fintype.card_prod, Fintype.card_prod, Fintype.card_prod, Fintype.card_prod]
        simp only [Fintype.card_fin]
        ring
      have hm2 :
          ((Finset.univ : Finset Mul2).filter (fun w => (layer2 w).isMul = true)).card =
          r * N ^ 2 + s * N ^ 2 + s * N ^ 2 := by
        have hmap :
            ((Finset.univ : Finset Mul2).filter (fun w => (layer2 w).isMul = true)) =
            (Finset.univ :
              Finset ((Fin N × Fin N × Fin r) ⊕ (Fin N × Fin N × Fin s) ⊕ (Fin N × Fin N × Fin s))).map
              ⟨Sum.inr, Sum.inr_injective⟩ := by
          ext w
          rw [Finset.mem_filter, Finset.mem_map]
          rcases w with (_ | (_ | (_ | _))) | (_ | (_ | _)) <;>
            simp [layer2, RingOp.isMul]
        simp only [hmap, Finset.card_map, Finset.card_univ, Fintype.card_sum,
          Fintype.card_prod, Fintype.card_fin]
        ring
      have hm3 :
          ((Finset.univ : Finset Mul3).filter (fun w => (layer3 w).isMul = true)).card =
          s * N ^ 2 := by
        have hmap :
            ((Finset.univ : Finset Mul3).filter (fun w => (layer3 w).isMul = true)) =
            (Finset.univ : Finset (Fin N × Fin N × Fin s)).map
              ⟨Sum.inr, Sum.inr_injective⟩ := by
          ext w
          rw [Finset.mem_filter, Finset.mem_map]
          rcases w with (_ | (_ | (_ | _))) | _ <;>
            simp [layer3, RingOp.isMul]
        rw [hmap, Finset.card_map, Finset.card_univ, Fintype.card_prod, Fintype.card_prod]
        simp only [Fintype.card_fin]
        ring
      simp only [C_upd, RingCircuit.muls, RingCircuit.muls_comp, RingCircuit.muls_ofAddCircuit,
        hm1, hm2, hm3]
      ring
  · intro N Q r_step s_step hN hQ hRank
    have hsum_eq :
        N ^ 3 + (∑ q : Fin Q, 3 * (r_step q + s_step q) * N ^ 2) =
        refreshedFactorTotalMuls N (∑ q : Fin Q, (r_step q + s_step q)) := by
      unfold refreshedFactorTotalMuls
      have hpull :
          (∑ q : Fin Q, 3 * (r_step q + s_step q) * N ^ 2) =
          (3 * N ^ 2) * ∑ q : Fin Q, (r_step q + s_step q) := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro q _
        ring
      rw [hpull]
    rw [hsum_eq]
    exact refreshed_factor_quarter_power_rank_below_half_n225
      N Q (∑ q : Fin Q, (r_step q + s_step q)) hN hQ hRank

end PaperProofs.Sub225Complexity

end
