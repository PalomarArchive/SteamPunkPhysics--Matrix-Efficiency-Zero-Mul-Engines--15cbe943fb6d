module

/-
Formal verification of the Zero-Multiplier Shared 4-Column Signed-Ternary Horner Bit-Plane
Matrix Multiplication Kernel (`PaperProofs.SharedTernaryHorner`).

The runtime table builder (`buildT4Table`), signed lookup (`lookupT4`), shared input admission
(`prepareSharedT4Tables`), top-down Horner bit-plane accumulator (`hornerFoldTopDown`), and full
matrix evaluator (`hornerT4MatMul`) are typed strictly over `[AddCommGroup R]` — a typeclass
without any multiplication operator — syntactically certifying zero runtime multiplications in `R`,
and proved exact against `(W.map Int.cast * X)` over every `[CommRing R]`.
-/
public import Mathlib.Data.Matrix.Basic
public import PaperProofs.HyperplaneIncidence
public import Mathlib.Tactic

@[expose] public section

namespace PaperProofs.SharedTernaryHorner

open scoped BigOperators

instance instNeZeroFive : NeZero (5 : ℕ) := ⟨Nat.succ_ne_zero 4⟩

/-! ## Part 1: Signed Trits and Addition-Only Group Action -/

/-- Signed ternary digit `{-1, 0, +1}`. -/
inductive Trit where
  | neg1
  | zero
  | pos1
deriving DecidableEq, Fintype, Repr

namespace Trit

/-- Integer value `-1, 0, +1` of a `Trit`. -/
def toInt : Trit → ℤ
  | neg1 => -1
  | zero => 0
  | pos1 => 1

/-- Purely additive action of a `Trit` on any `[AddCommGroup R]` (requires NO `Mul R` instance). -/
def applyAdd {R : Type*} [AddCommGroup R] : Trit → R → R
  | neg1, x => -x
  | zero, _ => 0
  | pos1, x => x

theorem applyAdd_eq_zsmul {R : Type*} [AddCommGroup R] (t : Trit) (x : R) :
    t.applyAdd x = t.toInt • x := by
  cases t <;> simp [applyAdd, toInt]

theorem applyAdd_eq_intCast_mul {R : Type*} [CommRing R] (t : Trit) (x : R) :
    t.applyAdd x = (t.toInt : R) * x := by
  cases t <;> simp [applyAdd, toInt]

theorem applyAdd_eq_mul (t : Trit) (x : ℤ) :
    t.applyAdd x = t.toInt * x := by
  cases t <;> simp [applyAdd, toInt]

end Trit

/-! ## Part 2: Lossless Non-Adjacent Form (NAF) Recoding and Addition-Only Evaluation -/

/-- Single step of two's-complement Non-Adjacent Form (NAF) signed-digit recoding. -/
def nafStep (n : ℤ) : Trit × ℤ :=
  if n % 2 = 0 then
    (.zero, n / 2)
  else if n % 4 = 1 then
    (.pos1, (n - 1) / 2)
  else
    (.neg1, (n + 1) / 2)

theorem nafStep_spec (n : ℤ) :
    (nafStep n).1.toInt + 2 * (nafStep n).2 = n := by
  unfold nafStep
  split_ifs with h2 h4 <;> simp [Trit.toInt] <;> omega

theorem nafStep_next_even (n : ℤ) (hne : (nafStep n).1 ≠ .zero) :
    (nafStep n).2 % 2 = 0 := by
  unfold nafStep at hne ⊢
  split_ifs at hne ⊢ with h2 h4
  · exact False.elim (hne rfl)
  · omega
  · omega

theorem nafStep_bound {P n : ℤ} (hlo : -(2 * P) ≤ n) (hhi : n ≤ 2 * P) :
    -P ≤ (nafStep n).2 ∧ (nafStep n).2 ≤ P := by
  unfold nafStep
  split_ifs with h2 h4 <;> omega

theorem nafStep_unit_zero {n : ℤ} (hlo : -1 ≤ n) (hhi : n ≤ 1) :
    (nafStep n).2 = 0 := by
  unfold nafStep
  split_ifs with h2 h4 <;> omega

/-- Fixed-step NAF extraction loop producing `steps` trits from least-significant bit-plane upward. -/
def nafRecodeAux : ℕ → ℤ → List Trit
  | 0, _ => []
  | k + 1, n =>
    let step := nafStep n
    step.1 :: nafRecodeAux k step.2

/-- Non-Adjacent Form recoder for signed integers `n` with `n.natAbs < 2 ^ fuel`
(producing `fuel + 1` bit-planes to accommodate the potential top carry plane). -/
def nafRecode (fuel : ℕ) (n : ℤ) : List Trit :=
  nafRecodeAux (fuel + 1) n

@[simp] theorem length_nafRecodeAux (steps : ℕ) (n : ℤ) :
    (nafRecodeAux steps n).length = steps := by
  induction steps generalizing n with
  | zero => rfl
  | succ k ih => simp [nafRecodeAux, ih]

@[simp] theorem length_nafRecode (fuel : ℕ) (n : ℤ) :
    (nafRecode fuel n).length = fuel + 1 :=
  length_nafRecodeAux (fuel + 1) n

/-- Addition-only NAF list evaluator (LSB first): evaluates using ONLY `Trit.applyAdd`
and `hi + hi` doubling (`0` multiplications). -/
def nafEval : List Trit → ℤ
  | [] => 0
  | t :: ts =>
    let hi := nafEval ts
    t.applyAdd 1 + (hi + hi)

theorem nafEval_cons (t : Trit) (ts : List Trit) :
    nafEval (t :: ts) = t.toInt + 2 * nafEval ts := by
  simp only [nafEval, Trit.applyAdd_eq_mul]
  ring

private theorem nafEval_recodeAux_exact (fuel : ℕ) (n : ℤ)
    (hlo : -((2 : ℤ) ^ fuel) ≤ n) (hhi : n ≤ (2 : ℤ) ^ fuel) :
    nafEval (nafRecodeAux (fuel + 1) n) = n := by
  induction fuel generalizing n with
  | zero =>
    simp only [pow_zero] at hlo hhi
    simp only [nafRecodeAux, nafEval_cons, nafEval]
    have hz : (nafStep n).2 = 0 := nafStep_unit_zero hlo hhi
    have hsp := nafStep_spec n
    omega
  | succ m ih =>
    have hpow : ((2 : ℤ) ^ (m + 1)) = 2 * ((2 : ℤ) ^ m) := by ring
    rw [hpow] at hlo hhi
    have hb := nafStep_bound hlo hhi
    calc nafEval (nafRecodeAux (m + 1 + 1) n)
      _ = (nafStep n).1.toInt + 2 * nafEval (nafRecodeAux (m + 1) (nafStep n).2) := by
          simp only [nafRecodeAux, nafEval_cons]
      _ = (nafStep n).1.toInt + 2 * (nafStep n).2 := by
          rw [ih (nafStep n).2 hb.1 hb.2]
      _ = n := nafStep_spec n

/-- **Exact Lossless NAF Recoding (`nafEval_recode_exact`):**
For every `n : ℤ` and `fuel : ℕ` with `n.natAbs < 2 ^ fuel`, evaluating `nafRecode fuel n`
via addition-only doubling recovers `n` with zero error. -/
theorem nafEval_recode_exact (fuel : ℕ) (n : ℤ) (hbound : n.natAbs < 2 ^ fuel) :
    nafEval (nafRecode fuel n) = n := by
  have habs : (n.natAbs : ℤ) < (2 : ℤ) ^ fuel := by exact_mod_cast hbound
  have h1 : -((2 : ℤ) ^ fuel) ≤ n ∧ n ≤ (2 : ℤ) ^ fuel := by omega
  exact nafEval_recodeAux_exact fuel n h1.1 h1.2

/-- Predicate asserting that no two adjacent trits in a `List Trit` are both nonzero. -/
def IsNonAdjacent : List Trit → Prop
  | [] => True
  | [_] => True
  | t₁ :: t₂ :: rest => (t₁ = .zero ∨ t₂ = .zero) ∧ IsNonAdjacent (t₂ :: rest)

private theorem nafStep_fst_of_even (q : ℤ) (hq : q % 2 = 0) :
    (nafStep q).1 = .zero := by
  unfold nafStep
  rw [if_pos hq]

private theorem nafRecodeAux_nonadjacent (steps : ℕ) (n : ℤ) :
    IsNonAdjacent (nafRecodeAux steps n) := by
  induction steps generalizing n with
  | zero => trivial
  | succ k ih =>
    cases k with
    | zero =>
      simp [nafRecodeAux, IsNonAdjacent]
    | succ m =>
      simp only [nafRecodeAux, IsNonAdjacent]
      refine ⟨?_, ih (nafStep n).2⟩
      by_cases h1 : (nafStep n).1 = .zero
      · exact Or.inl h1
      · exact Or.inr (nafStep_fst_of_even (nafStep n).2 (nafStep_next_even n h1))

/-- **Non-Adjacency Guarantee (`naf_nonadjacent`):**
No two consecutive bit-planes of `nafRecode fuel n` are simultaneously nonzero. -/
theorem naf_nonadjacent (fuel : ℕ) (n : ℤ) :
    IsNonAdjacent (nafRecode fuel n) :=
  nafRecodeAux_nonadjacent (fuel + 1) n

private theorem nafRecodeAux_eq_of_nonadjacent :
    ∀ (ts : List Trit), IsNonAdjacent ts → nafRecodeAux ts.length (nafEval ts) = ts
  | [], _ => rfl
  | [t₀], _ => by
    cases t₀ <;> decide
  | t₀ :: t₁ :: rest, hna => by
    obtain ⟨hpair, htail⟩ := hna
    have ih := nafRecodeAux_eq_of_nonadjacent (t₁ :: rest) htail
    have hstep : nafStep (nafEval (t₀ :: t₁ :: rest)) = (t₀, nafEval (t₁ :: rest)) := by
      rcases hpair with rfl | rfl
      · rw [nafEval_cons]
        change nafStep (0 + 2 * nafEval (t₁ :: rest)) = (Trit.zero, nafEval (t₁ :: rest))
        rw [zero_add]
        unfold nafStep
        have hev : (2 * nafEval (t₁ :: rest)) % 2 = 0 := by omega
        rw [if_pos hev]
        ext <;> [rfl; omega]
      · simp only [nafEval_cons]
        have h1 : Trit.zero.toInt = 0 := rfl
        rw [h1, zero_add]
        cases t₀ with
        | zero =>
          unfold nafStep
          have hev : (Trit.zero.toInt + 2 * (2 * nafEval rest)) % 2 = 0 := by
            simp [Trit.toInt]
          rw [if_pos hev]
          simp [Trit.toInt]
        | pos1 =>
          unfold nafStep
          have hodd : (Trit.pos1.toInt + 2 * (2 * nafEval rest)) % 2 ≠ 0 := by
            simp [Trit.toInt]
          have hmod4 : (Trit.pos1.toInt + 2 * (2 * nafEval rest)) % 4 = 1 := by
            simp only [Trit.toInt]; omega
          rw [if_neg hodd, if_pos hmod4]
          ext <;> [rfl; (simp only [Trit.toInt]; omega)]
        | neg1 =>
          unfold nafStep
          have hodd : (Trit.neg1.toInt + 2 * (2 * nafEval rest)) % 2 ≠ 0 := by
            simp [Trit.toInt]
          have hmod4 : (Trit.neg1.toInt + 2 * (2 * nafEval rest)) % 4 ≠ 1 := by
            simp only [Trit.toInt]; omega
          rw [if_neg hodd, if_neg hmod4]
          ext <;> [rfl; (simp only [Trit.toInt]; omega)]
    simp only [List.length_cons, nafRecodeAux]
    rw [hstep]
    exact congrArg (List.cons t₀) ih

/-- **Canonical Uniqueness of Non-Adjacent Form (`nafRecode_unique`):**
Any non-adjacent signed-ternary list `ts : List Trit` of length `fuel + 1` evaluating to `n`
is uniquely equal to `nafRecode fuel n`. -/
theorem nafRecode_unique (fuel : ℕ) (n : ℤ) (ts : List Trit)
    (hlen : ts.length = fuel + 1) (hna : IsNonAdjacent ts) (heval : nafEval ts = n) :
    ts = nafRecode fuel n := by
  unfold nafRecode
  rw [← hlen, ← heval]
  exact (nafRecodeAux_eq_of_nonadjacent ts hna).symm

/-! ## Part 3: Shared 4-Column Signed-Ternary Table Over Pure `[AddCommGroup R]` -/

/-- Signed radix-3 code `c ∈ [-40, 40]` for a 4-trit tuple `(t0, t1, t2, t3)`. -/
def t4Code (t0 t1 t2 t3 : Trit) : ℤ :=
  t0.toInt + 3 * t1.toInt + 9 * t2.toInt + 27 * t3.toInt

theorem t4Code_bounds (t0 t1 t2 t3 : Trit) :
    -40 ≤ t4Code t0 t1 t2 t3 ∧ t4Code t0 t1 t2 t3 ≤ 40 := by
  cases t0 <;> cases t1 <;> cases t2 <;> cases t3 <;> decide

theorem t4Code_injective :
    Function.Injective (fun t : Trit × Trit × Trit × Trit => t4Code t.1 t.2.1 t.2.2.1 t.2.2.2) := by
  rintro ⟨a0, a1, a2, a3⟩ ⟨b0, b1, b2, b3⟩ h
  revert h
  cases a0 <;> cases a1 <;> cases a2 <;> cases a3 <;>
    cases b0 <;> cases b1 <;> cases b2 <;> cases b3 <;> decide

/-- Purely additive 2-column signed-ternary pair table (`9` entries for `(d0 + 1) + 3*(d1 + 1)`),
built using ONLY `+`, `-`, and `0` in `[AddCommGroup R]`. -/
def pair01 {R : Type*} [AddCommGroup R] (u0 u1 : R) : Fin 9 → R
  | ⟨0, _⟩ => -(u0 + u1)
  | ⟨1, _⟩ => -u1
  | ⟨2, _⟩ => u0 - u1
  | ⟨3, _⟩ => -u0
  | ⟨4, _⟩ => 0
  | ⟨5, _⟩ => u0
  | ⟨6, _⟩ => -(u0 - u1)
  | ⟨7, _⟩ => u1
  | ⟨8, _⟩ => u0 + u1

/-- **Zero-Multiplier 41-Entry Canonical Signed-Ternary Table (`buildT4Table`):**
Constructs the nonnegative combinations `0 .. 40` of `(v0, v1, v2, v3)` over `[AddCommGroup R]`
using ONLY `+`, `-`, and `0` (`R` carries NO `Mul` instance). -/
def buildT4Table {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 : R) : Fin 41 → R :=
  fun c =>
    pair01 v0 v1 ⟨(c.val + 40) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
    pair01 v2 v3 ⟨(c.val + 40) / 9, Nat.div_lt_of_lt_mul (Nat.add_lt_add_right c.isLt 40)⟩

/-- **Zero-Multiplier Signed Table Readout (`lookupT4`):**
Reads `tbl[code]` for `code ≥ 0` and `-tbl[-code]` for `code < 0` using ONLY `[AddCommGroup R]`. -/
def lookupT4 {R : Type*} [AddCommGroup R] (tbl : Fin 41 → R) (code : ℤ) : R :=
  if 0 ≤ code then
    if h : code.toNat < 41 then tbl ⟨code.toNat, h⟩ else 0
  else
    if h : (-code).toNat < 41 then -tbl ⟨(-code).toNat, h⟩ else 0

/-- Pure `[AddCommGroup R]` exactness of the 41-entry signed-ternary table across all `81` 4-trit tuples. -/
theorem lookupT4_eq_four_applyAdd {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 : R)
    (t0 t1 t2 t3 : Trit) :
    lookupT4 (buildT4Table v0 v1 v2 v3) (t4Code t0 t1 t2 t3) =
      t0.applyAdd v0 + t1.applyAdd v1 + t2.applyAdd v2 + t3.applyAdd v3 := by
  cases t0 <;> cases t1 <;> cases t2 <;> cases t3 <;>
    · dsimp [t4Code, Trit.toInt, lookupT4, buildT4Table, pair01, Trit.applyAdd]
      abel

/-- **4-Column Signed-Ternary Table Exactness (`lookupT4_eq_four_sum`):**
Over every `[CommRing R]`, `lookupT4 (buildT4Table v0 v1 v2 v3) (t4Code t0 t1 t2 t3)` equals
the exact 4-term inner product `t0 * v0 + t1 * v1 + t2 * v2 + t3 * v3` for all `81` trit tuples. -/
theorem lookupT4_eq_four_sum {R : Type*} [CommRing R] (v0 v1 v2 v3 : R)
    (t0 t1 t2 t3 : Trit) :
    lookupT4 (buildT4Table v0 v1 v2 v3) (t4Code t0 t1 t2 t3) =
      (t0.toInt : R) * v0 + (t1.toInt : R) * v1 +
      (t2.toInt : R) * v2 + (t3.toInt : R) * v3 := by
  rw [lookupT4_eq_four_applyAdd]
  simp only [Trit.applyAdd_eq_intCast_mul]

/-! ## Part 4: Zero-Multiplier Top-Down Horner Bit-Plane Matrix Multiplication -/

/-- Block-column index `4 * b + c` inside `Fin (4 * B)`. -/
def blockCol {B : ℕ} (b : Fin B) (c : Fin 4) : Fin (4 * B) :=
  ⟨4 * b.val + c.val,
    Nat.lt_of_lt_of_le (Nat.mul_succ 4 b.val ▸ Nat.add_lt_add_left c.isLt (4 * b.val))
      (Nat.mul_le_mul_left 4 b.isLt)⟩

/-- Bijection `Fin B × Fin 4 ≃ Fin (4 * B)` partitioning `4 * B` columns into `B` 4-column blocks. -/
def finBlockEquiv (B : ℕ) : Fin B × Fin 4 ≃ Fin (4 * B) where
  toFun bc := blockCol bc.1 bc.2
  invFun k := (⟨k.val / 4, by omega⟩, ⟨k.val % 4, by omega⟩)
  left_inv := by
    rintro ⟨⟨b, hb⟩, ⟨c, hc⟩⟩
    ext <;> dsimp [blockCol] <;> omega
  right_inv := by
    rintro ⟨k, hk⟩
    ext
    dsimp [blockCol]
    omega

/-- Offline compiled resident bit-plane plan storing `numPlanes` bit-planes of 4-column signed codes. -/
structure CompiledT4Plan (m B : ℕ) where
  numPlanes : ℕ
  codes : Fin m → ℕ → Fin B → ℤ

/-- Offline compilation of an integer weight matrix `W : Matrix (Fin m) (Fin (4 * B)) ℤ`
into NAF bit-planes of 4-column `t4Code` indices. -/
def compileT4Plan {m B : ℕ} (fuel : ℕ) (W : Matrix (Fin m) (Fin (4 * B)) ℤ) :
    CompiledT4Plan m B where
  numPlanes := fuel + 1
  codes := fun i p b =>
    t4Code
      ((nafRecode fuel (W i (blockCol b 0))).getD p .zero)
      ((nafRecode fuel (W i (blockCol b 1))).getD p .zero)
      ((nafRecode fuel (W i (blockCol b 2))).getD p .zero)
      ((nafRecode fuel (W i (blockCol b 3))).getD p .zero)

/-- Shared right-operand admission: precomputes the 41-entry `T4` table once per 4-row block `b`
and column `j` of `X`, shared across all left-matrix rows `i` (and across multiple weight banks).
Requires ONLY `[AddCommGroup R]` (`0` multiplications). -/
def prepareSharedT4Tables {R : Type*} [AddCommGroup R] {B n : ℕ}
    (X : Matrix (Fin (4 * B)) (Fin n) R) (j : Fin n) (b : Fin B) : Fin 41 → R :=
  buildT4Table
    (X (blockCol b 0) j)
    (X (blockCol b 1) j)
    (X (blockCol b 2) j)
    (X (blockCol b 3) j)

/-- Top-down Horner bit-plane accumulator folding plane `k - 1` down to `0` via doubling
`(acc + acc) + planeSum p` using ONLY `[AddCommGroup R]` (`0` multiplications). -/
def hornerFoldTopDown {R : Type*} [AddCommGroup R] (planeSum : ℕ → R) : ℕ → R → R
  | 0, acc => acc
  | k + 1, acc => hornerFoldTopDown planeSum k ((acc + acc) + planeSum k)

/-- **Zero-Multiplier Shared-T4 Horner Matrix Product (`hornerT4MatMul`):**
Typed strictly over `[AddCommGroup R]` (where `*` does not exist!), syntactically certifying
that runtime matrix evaluation executes ZERO multiplications in `R`. -/
def hornerT4MatMul {R : Type*} [AddCommGroup R] {m B n : ℕ}
    (plan : CompiledT4Plan m B) (X : Matrix (Fin (4 * B)) (Fin n) R) :
    Matrix (Fin m) (Fin n) R :=
  let sharedTables := prepareSharedT4Tables X
  Matrix.of fun i j =>
    hornerFoldTopDown
      (fun p => ∑ b : Fin B, lookupT4 (sharedTables j b) (plan.codes i p b))
      plan.numPlanes
      0

theorem hornerFoldTopDown_eq_sum {R : Type*} [CommRing R]
    (planeSum : ℕ → R) (k : ℕ) (acc : R) :
    hornerFoldTopDown planeSum k acc =
      (2 : R) ^ k * acc + ∑ p ∈ Finset.range k, (2 : R) ^ p * planeSum p := by
  induction k generalizing acc with
  | zero => simp [hornerFoldTopDown]
  | succ k ih =>
    simp only [hornerFoldTopDown]
    rw [ih, Finset.sum_range_succ]
    ring

private theorem nafEval_eq_plane_sum (ts : List Trit) :
    nafEval ts = ∑ p ∈ Finset.range ts.length, (2 : ℤ) ^ p * (ts.getD p .zero).toInt := by
  induction ts with
  | nil => simp [nafEval]
  | cons t tl ih =>
    rw [nafEval_cons, ih, List.length_cons, Finset.sum_range_succ']
    simp only [List.getD_cons_zero, List.getD_cons_succ, pow_zero, one_mul]
    rw [Finset.mul_sum]
    have hmul :
        ∑ k ∈ Finset.range tl.length, 2 * ((2 : ℤ) ^ k * (tl.getD k .zero).toInt) =
        ∑ k ∈ Finset.range tl.length, (2 : ℤ) ^ (k + 1) * (tl.getD k .zero).toInt := by
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [hmul]
    ring

private theorem intCast_eq_recode_plane_sum {R : Type*} [CommRing R]
    (fuel : ℕ) (w : ℤ) (hw : w.natAbs < 2 ^ fuel) :
    (w : R) =
      ∑ p ∈ Finset.range (fuel + 1),
        (2 : R) ^ p * (((nafRecode fuel w).getD p .zero).toInt : R) := by
  have heq : w = ∑ p ∈ Finset.range (fuel + 1),
      (2 : ℤ) ^ p * ((nafRecode fuel w).getD p .zero).toInt := by
    calc w = nafEval (nafRecode fuel w) := (nafEval_recode_exact fuel w hw).symm
      _ = ∑ p ∈ Finset.range (nafRecode fuel w).length,
            (2 : ℤ) ^ p * ((nafRecode fuel w).getD p .zero).toInt := nafEval_eq_plane_sum _
      _ = _ := by rw [length_nafRecode]
  conv_lhs => rw [heq]
  push_cast
  rfl

/-- **Exact Zero-Multiplier Horner Bit-Plane Matrix Multiplication (`hornerT4MatMul_exact`):**
For every integer weight matrix `W : Matrix (Fin m) (Fin (4 * B)) ℤ` bounded by `2 ^ fuel`
and every right-operand matrix `X : Matrix (Fin (4 * B)) (Fin n) R` over a `CommRing R`,
the `[AddCommGroup R]`-only evaluator `hornerT4MatMul (compileT4Plan fuel W) X` equals the
exact ring matrix product `(W.map Int.cast * X)` at every entry `(i, j)`. -/
theorem hornerT4MatMul_exact {R : Type*} [CommRing R] {m B n : ℕ}
    (fuel : ℕ) (W : Matrix (Fin m) (Fin (4 * B)) ℤ)
    (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel)
    (X : Matrix (Fin (4 * B)) (Fin n) R) (i : Fin m) (j : Fin n) :
    hornerT4MatMul (compileT4Plan fuel W) X i j =
      (W.map (Int.cast : ℤ → R) * X) i j := by
  simp only [hornerT4MatMul, Matrix.of_apply, hornerFoldTopDown_eq_sum, mul_zero, zero_add,
    compileT4Plan, prepareSharedT4Tables]
  have hlookup : ∀ (p : ℕ) (b : Fin B),
      lookupT4 (buildT4Table (X (blockCol b 0) j) (X (blockCol b 1) j)
        (X (blockCol b 2) j) (X (blockCol b 3) j))
        (t4Code
          ((nafRecode fuel (W i (blockCol b 0))).getD p .zero)
          ((nafRecode fuel (W i (blockCol b 1))).getD p .zero)
          ((nafRecode fuel (W i (blockCol b 2))).getD p .zero)
          ((nafRecode fuel (W i (blockCol b 3))).getD p .zero)) =
      ∑ c : Fin 4,
        (((nafRecode fuel (W i (blockCol b c))).getD p .zero).toInt : R) * X (blockCol b c) j := by
    intro p b
    rw [lookupT4_eq_four_sum, Fin.sum_univ_four]
  simp_rw [hlookup, Finset.mul_sum]
  rw [Finset.sum_comm]
  have hblock : ∀ b : Fin B,
      (∑ x ∈ Finset.range (fuel + 1),
        ∑ c : Fin 4,
          (2 : R) ^ x *
            ((((nafRecode fuel (W i (blockCol b c))).getD x .zero).toInt : R) *
              X (blockCol b c) j)) =
      ∑ c : Fin 4, (W i (blockCol b c) : R) * X (blockCol b c) j := by
    intro b
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro c _
    have hmul_assoc :
        (∑ x ∈ Finset.range (fuel + 1),
          (2 : R) ^ x *
            ((((nafRecode fuel (W i (blockCol b c))).getD x .zero).toInt : R) *
              X (blockCol b c) j)) =
        (∑ x ∈ Finset.range (fuel + 1),
          (2 : R) ^ x * (((nafRecode fuel (W i (blockCol b c))).getD x .zero).toInt : R)) *
          X (blockCol b c) j := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro x _
      ring
    rw [hmul_assoc, ← intCast_eq_recode_plane_sum fuel (W i (blockCol b c)) (hW i (blockCol b c))]
  simp_rw [hblock]
  rw [Matrix.mul_apply]
  simp only [Matrix.map_apply]
  calc
    (∑ b : Fin B, ∑ c : Fin 4, (W i (blockCol b c) : R) * X (blockCol b c) j) =
      ∑ bc : Fin B × Fin 4, (W i (blockCol bc.1 bc.2) : R) * X (blockCol bc.1 bc.2) j :=
      (Fintype.sum_prod_type
        (fun bc : Fin B × Fin 4 => (W i (blockCol bc.1 bc.2) : R) * X (blockCol bc.1 bc.2) j)).symm
    _ = ∑ k : Fin (4 * B), (W i k : R) * X k j :=
      Fintype.sum_equiv (finBlockEquiv B)
        (fun bc => (W i (blockCol bc.1 bc.2) : R) * X (blockCol bc.1 bc.2) j)
        (fun k => (W i k : R) * X k j)
        (fun _ => rfl)

/-! ## Part 5: Shared 5-Column (`CSD-Horner-T5`) 243-Code Table & Zero-Multiplier Matrix Product -/

/-- Signed radix-3 code `c ∈ [-121, 121]` for a 5-trit tuple `(t0, t1, t2, t3, t4)`. -/
def t5Code (t0 t1 t2 t3 t4 : Trit) : ℤ :=
  t0.toInt + 3 * t1.toInt + 9 * t2.toInt + 27 * t3.toInt + 81 * t4.toInt

theorem t5Code_bounds (t0 t1 t2 t3 t4 : Trit) :
    -121 ≤ t5Code t0 t1 t2 t3 t4 ∧ t5Code t0 t1 t2 t3 t4 ≤ 121 := by
  cases t0 <;> cases t1 <;> cases t2 <;> cases t3 <;> cases t4 <;> decide

theorem t5Code_injective :
    Function.Injective
      (fun t : Trit × Trit × Trit × Trit × Trit =>
        t5Code t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2) := by
  rintro ⟨a0, a1, a2, a3, a4⟩ ⟨b0, b1, b2, b3, b4⟩ h
  dsimp only at h
  have hsplit : ∀ x0 x1 x2 x3 x4 : Trit,
      t5Code x0 x1 x2 x3 x4 = t4Code x0 x1 x2 x3 + 81 * x4.toInt := by
    intro x0 x1 x2 x3 x4
    rfl
  rw [hsplit, hsplit] at h
  have ha := t4Code_bounds a0 a1 a2 a3
  have hb := t4Code_bounds b0 b1 b2 b3
  have h4 : a4 = b4 := by
    cases a4 <;> cases b4 <;> simp only [Trit.toInt] at h <;> first | rfl | omega
  subst h4
  have ht4 : t4Code a0 a1 a2 a3 = t4Code b0 b1 b2 b3 := by omega
  have hinj4 := t4Code_injective (a₁ := (a0, a1, a2, a3)) (a₂ := (b0, b1, b2, b3)) ht4
  cases hinj4
  rfl

/-- Purely additive 1-column signed-ternary table (`-u, 0, +u`), built over `[AddCommGroup R]`. -/
def singleTritTable {R : Type*} [AddCommGroup R] (u : R) : Fin 3 → R
  | ⟨0, _⟩ => -u
  | ⟨1, _⟩ => 0
  | ⟨2, _⟩ => u

/-- **Zero-Multiplier 243-Entry 5-Column Signed-Ternary Table (`buildT5Table`):**
Constructs all `243` signed combinations `0 .. 242` (`code + 121` for `code ∈ [-121, 121]`)
of `(v0, v1, v2, v3, v4)` over `[AddCommGroup R]` using ONLY `+`, `-`, and `0` (`0` multiplications). -/
def buildT5Table {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 v4 : R) : Fin 243 → R :=
  fun c =>
    pair01 v0 v1 ⟨c.val % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
    pair01 v2 v3 ⟨(c.val / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
    singleTritTable v4 ⟨c.val / 81, Nat.div_lt_of_lt_mul c.isLt⟩

/-- **Zero-Multiplier 243-Code Signed Table Readout (`lookupT5`):**
Maps signed code `code ∈ [-121, 121]` to shifted index `code + 121 ∈ [0, 242]` in `[AddCommGroup R]`. -/
def lookupT5 {R : Type*} [AddCommGroup R] (tbl : Fin 243 → R) (code : ℤ) : R :=
  let shifted : ℤ := code + 121
  if 0 ≤ shifted then
    if h : shifted.toNat < 243 then tbl ⟨shifted.toNat, h⟩ else 0
  else 0

private def tritPairIdx (t0 t1 : Trit) : Fin 9 :=
  ⟨((t0.toInt + 1) + 3 * (t1.toInt + 1)).toNat, by cases t0 <;> cases t1 <;> decide⟩

private def tritSingleIdx (t : Trit) : Fin 3 :=
  ⟨(t.toInt + 1).toNat, by cases t <;> decide⟩

private theorem pair01_eq_two_applyAdd {R : Type*} [AddCommGroup R] (u0 u1 : R) (t0 t1 : Trit) :
    pair01 u0 u1 (tritPairIdx t0 t1) = t0.applyAdd u0 + t1.applyAdd u1 := by
  cases t0 <;> cases t1 <;>
    · simp [tritPairIdx, pair01, Trit.toInt, Trit.applyAdd]
      try abel

private theorem singleTritTable_eq_applyAdd {R : Type*} [AddCommGroup R] (u : R) (t : Trit) :
    singleTritTable u (tritSingleIdx t) = t.applyAdd u := by
  cases t <;>
    simp [tritSingleIdx, singleTritTable, Trit.toInt, Trit.applyAdd]

private theorem t5Code_shifted_digits (t0 t1 t2 t3 t4 : Trit) :
    let s : ℤ := t5Code t0 t1 t2 t3 t4 + 121
    0 ≤ s ∧
    s.toNat < 243 ∧
    s.toNat % 9 = (tritPairIdx t0 t1).val ∧
    (s.toNat / 9) % 9 = (tritPairIdx t2 t3).val ∧
    s.toNat / 81 = (tritSingleIdx t4).val := by
  cases t0 <;> cases t1 <;> cases t2 <;> cases t3 <;> cases t4 <;> decide

/-- **5-Column Pure `[AddCommGroup R]` Signed-Ternary Table Exactness (`lookupT5_eq_five_sum`):**
Typed strictly over `[AddCommGroup R]` (where `*` does not exist), `lookupT5` over `buildT5Table`
evaluates the exact 5-column signed sum across all `243` 5-trit tuples `(t0, t1, t2, t3, t4)`. -/
theorem lookupT5_eq_five_sum {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 v4 : R)
    (t0 t1 t2 t3 t4 : Trit) :
    lookupT5 (buildT5Table v0 v1 v2 v3 v4) (t5Code t0 t1 t2 t3 t4) =
      t0.applyAdd v0 + t1.applyAdd v1 + t2.applyAdd v2 + t3.applyAdd v3 + t4.applyAdd v4 := by
  obtain ⟨hnonneg, hlt, h01, h23, h4⟩ := t5Code_shifted_digits t0 t1 t2 t3 t4
  unfold lookupT5
  dsimp only
  rw [if_pos hnonneg, dif_pos hlt]
  unfold buildT5Table
  dsimp only
  have hp01 : (⟨(t5Code t0 t1 t2 t3 t4 + 121).toNat % 9, by omega⟩ : Fin 9) = tritPairIdx t0 t1 :=
    Fin.ext h01
  have hp23 :
      (⟨((t5Code t0 t1 t2 t3 t4 + 121).toNat / 9) % 9, by omega⟩ : Fin 9) = tritPairIdx t2 t3 :=
    Fin.ext h23
  have hs4 : (⟨(t5Code t0 t1 t2 t3 t4 + 121).toNat / 81, by omega⟩ : Fin 3) = tritSingleIdx t4 :=
    Fin.ext h4
  rw [hp01, hp23, hs4, pair01_eq_two_applyAdd, pair01_eq_two_applyAdd, singleTritTable_eq_applyAdd]
  abel

/-- Ring inner-product corollary of `lookupT5_eq_five_sum` over any `[CommRing R]`. -/
theorem lookupT5_eq_five_ring_sum {R : Type*} [CommRing R] (v0 v1 v2 v3 v4 : R)
    (t0 t1 t2 t3 t4 : Trit) :
    lookupT5 (buildT5Table v0 v1 v2 v3 v4) (t5Code t0 t1 t2 t3 t4) =
      (t0.toInt : R) * v0 + (t1.toInt : R) * v1 + (t2.toInt : R) * v2 +
      (t3.toInt : R) * v3 + (t4.toInt : R) * v4 := by
  rw [lookupT5_eq_five_sum]
  simp only [Trit.applyAdd_eq_intCast_mul]

/-- Block-column index `5 * b + c` inside `Fin (5 * B)`. -/
def blockCol5 {B : ℕ} (b : Fin B) (c : Fin 5) : Fin (5 * B) :=
  ⟨5 * b.val + c.val,
    Nat.lt_of_lt_of_le (Nat.mul_succ 5 b.val ▸ Nat.add_lt_add_left c.isLt (5 * b.val))
      (Nat.mul_le_mul_left 5 b.isLt)⟩

/-- Bijection `Fin B × Fin 5 ≃ Fin (5 * B)` partitioning `5 * B` columns into `B` 5-column blocks. -/
def finBlockEquiv5 (B : ℕ) : Fin B × Fin 5 ≃ Fin (5 * B) where
  toFun bc := blockCol5 bc.1 bc.2
  invFun k := (⟨k.val / 5, by omega⟩, ⟨k.val % 5, by omega⟩)
  left_inv := by
    rintro ⟨⟨b, hb⟩, ⟨c, hc⟩⟩
    ext <;> dsimp [blockCol5] <;> omega
  right_inv := by
    rintro ⟨k, hk⟩
    ext
    dsimp [blockCol5]
    omega

/-- Offline compiled resident bit-plane plan storing `numPlanes` bit-planes of 5-column `t5Code` indices. -/
structure CompiledT5Plan (m B : ℕ) where
  numPlanes : ℕ
  codes : Fin m → ℕ → Fin B → ℤ

/-- Offline compilation of an integer weight matrix `W : Matrix (Fin m) (Fin (5 * B)) ℤ`
into NAF bit-planes of 5-column `t5Code` indices. -/
def compileT5Plan {m B : ℕ} (fuel : ℕ) (W : Matrix (Fin m) (Fin (5 * B)) ℤ) :
    CompiledT5Plan m B where
  numPlanes := fuel + 1
  codes := fun i p b =>
    t5Code
      ((nafRecode fuel (W i (blockCol5 b 0))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 1))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 2))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 3))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 4))).getD p .zero)

/-- Shared right-operand admission for `CSD-Horner-T5`: precomputes the 243-entry `T5` table once
per 5-row block `b` and column `j` of `X` using ONLY `[AddCommGroup R]` (`0` multiplications). -/
def prepareSharedT5Tables {R : Type*} [AddCommGroup R] {B n : ℕ}
    (X : Matrix (Fin (5 * B)) (Fin n) R) (j : Fin n) (b : Fin B) : Fin 243 → R :=
  buildT5Table
    (X (blockCol5 b 0) j)
    (X (blockCol5 b 1) j)
    (X (blockCol5 b 2) j)
    (X (blockCol5 b 3) j)
    (X (blockCol5 b 4) j)

/-- **Zero-Multiplier Shared-T5 Horner Matrix Product (`hornerT5MatMul`):**
Typed strictly over `[AddCommGroup R]`, syntactically certifying zero runtime multiplications in `R`. -/
def hornerT5MatMul {R : Type*} [AddCommGroup R] {m B n : ℕ}
    (plan : CompiledT5Plan m B) (X : Matrix (Fin (5 * B)) (Fin n) R) :
    Matrix (Fin m) (Fin n) R :=
  let sharedTables := prepareSharedT5Tables X
  Matrix.of fun i j =>
    hornerFoldTopDown
      (fun p => ∑ b : Fin B, lookupT5 (sharedTables j b) (plan.codes i p b))
      plan.numPlanes
      0

/-- **Exact Zero-Multiplier 5-Column Horner Matrix Multiplication (`hornerT5MatMul_exact`):**
For every integer weight matrix `W : Matrix (Fin m) (Fin (5 * B)) ℤ` bounded by `2 ^ fuel`
and every right-operand matrix `X : Matrix (Fin (5 * B)) (Fin n) R` over `[CommRing R]`,
the `[AddCommGroup R]`-only evaluator `hornerT5MatMul (compileT5Plan fuel W) X` equals
`(W.map Int.cast * X)` at every entry `(i, j)`. -/
theorem hornerT5MatMul_exact {R : Type*} [CommRing R] {m B n : ℕ}
    (fuel : ℕ) (W : Matrix (Fin m) (Fin (5 * B)) ℤ)
    (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel)
    (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n) :
    hornerT5MatMul (compileT5Plan fuel W) X i j =
      (W.map (Int.cast : ℤ → R) * X) i j := by
  simp only [hornerT5MatMul, Matrix.of_apply, hornerFoldTopDown_eq_sum, mul_zero, zero_add,
    compileT5Plan, prepareSharedT5Tables]
  have hlookup : ∀ (p : ℕ) (b : Fin B),
      lookupT5 (buildT5Table (X (blockCol5 b 0) j) (X (blockCol5 b 1) j)
        (X (blockCol5 b 2) j) (X (blockCol5 b 3) j) (X (blockCol5 b 4) j))
        (t5Code
          ((nafRecode fuel (W i (blockCol5 b 0))).getD p .zero)
          ((nafRecode fuel (W i (blockCol5 b 1))).getD p .zero)
          ((nafRecode fuel (W i (blockCol5 b 2))).getD p .zero)
          ((nafRecode fuel (W i (blockCol5 b 3))).getD p .zero)
          ((nafRecode fuel (W i (blockCol5 b 4))).getD p .zero)) =
      ∑ c : Fin 5,
        (((nafRecode fuel (W i (blockCol5 b c))).getD p .zero).toInt : R) *
          X (blockCol5 b c) j := by
    intro p b
    rw [lookupT5_eq_five_ring_sum, Fin.sum_univ_five]
  simp_rw [hlookup, Finset.mul_sum]
  rw [Finset.sum_comm]
  have hblock : ∀ b : Fin B,
      (∑ x ∈ Finset.range (fuel + 1),
        ∑ c : Fin 5,
          (2 : R) ^ x *
            ((((nafRecode fuel (W i (blockCol5 b c))).getD x .zero).toInt : R) *
              X (blockCol5 b c) j)) =
      ∑ c : Fin 5, (W i (blockCol5 b c) : R) * X (blockCol5 b c) j := by
    intro b
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro c _
    have hmul_assoc :
        (∑ x ∈ Finset.range (fuel + 1),
          (2 : R) ^ x *
            ((((nafRecode fuel (W i (blockCol5 b c))).getD x .zero).toInt : R) *
              X (blockCol5 b c) j)) =
        (∑ x ∈ Finset.range (fuel + 1),
          (2 : R) ^ x * (((nafRecode fuel (W i (blockCol5 b c))).getD x .zero).toInt : R)) *
          X (blockCol5 b c) j := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro x _
      ring
    rw [hmul_assoc,
      ← intCast_eq_recode_plane_sum fuel (W i (blockCol5 b c)) (hW i (blockCol5 b c))]
  simp_rw [hblock]
  rw [Matrix.mul_apply]
  simp only [Matrix.map_apply]
  calc
    (∑ b : Fin B, ∑ c : Fin 5, (W i (blockCol5 b c) : R) * X (blockCol5 b c) j) =
      ∑ bc : Fin B × Fin 5, (W i (blockCol5 bc.1 bc.2) : R) * X (blockCol5 bc.1 bc.2) j :=
      (Fintype.sum_prod_type
        (fun bc : Fin B × Fin 5 =>
          (W i (blockCol5 bc.1 bc.2) : R) * X (blockCol5 bc.1 bc.2) j)).symm
    _ = ∑ k : Fin (5 * B), (W i k : R) * X k j :=
      Fintype.sum_equiv (finBlockEquiv5 B)
        (fun bc => (W i (blockCol5 bc.1 bc.2) : R) * X (blockCol5 bc.1 bc.2) j)
        (fun k => (W i k : R) * X k j)
        (fun _ => rfl)

private theorem sum_range_mul_nat (m d : ℕ) (f : ℕ → ℕ) :
    (∑ k ∈ Finset.range (m * d), f k) =
      ∑ b ∈ Finset.range m, ∑ r ∈ Finset.range d, f (b * d + r) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Nat.succ_mul, Finset.sum_range_add, ih, Finset.sum_range_succ]

/-- **Exact BF16 Odd-Significand NAF Sparsity & Total Nonzero Count (`bf16_odd_mantissas_naf_stats`):**
Across all `128` odd 8-bit unsigned BF16 significands `2 * k + 1 ∈ {1, 3, ..., 255}` (`k ∈ Finset.range 128`),
canonical length-10 NAF recoding (`nafRecode 9`) produces at most `5` nonzero trits per significand, and the
exact sum of nonzero trit counts across all `128` odd significands equals `441` (mean `441 / 128`). -/
theorem bf16_odd_mantissas_naf_stats :
    (∀ k ∈ Finset.range 128,
      (nafRecode 9 (Int.ofNat (2 * k + 1))).countP (fun t => t != Trit.zero) ≤ 5) ∧
    (∑ k ∈ Finset.range 128,
      (nafRecode 9 (Int.ofNat (2 * k + 1))).countP (fun t => t != Trit.zero)) = 441 := by
  let f : ℕ → ℕ := fun k =>
    (nafRecode 9 (Int.ofNat (2 * k + 1))).countP (fun t => t != Trit.zero)
  change (∀ k ∈ Finset.range 128, f k ≤ 5) ∧ (∑ k ∈ Finset.range 128, f k) = 441
  have hbound_grid :
      ∀ b ∈ Finset.range 4, ∀ c ∈ Finset.range 4, ∀ r ∈ Finset.range 8,
        f ((b * 4 + c) * 8 + r) ≤ 5 := by
    decide
  have hsum_grid :
      (∑ b ∈ Finset.range 4, ∑ c ∈ Finset.range 4, ∑ r ∈ Finset.range 8,
        f ((b * 4 + c) * 8 + r)) = 441 := by
    decide
  refine ⟨?_, ?_⟩
  · intro k hk
    have hlt : k < 128 := Finset.mem_range.mp hk
    have hb : k / 32 ∈ Finset.range 4 := Finset.mem_range.mpr (by omega)
    have hc : (k / 8) % 4 ∈ Finset.range 4 := Finset.mem_range.mpr (by omega)
    have hr : k % 8 ∈ Finset.range 8 := Finset.mem_range.mpr (by omega)
    have hk_eq : ((k / 32) * 4 + (k / 8) % 4) * 8 + k % 8 = k := by omega
    simpa only [hk_eq] using hbound_grid (k / 32) hb ((k / 8) % 4) hc (k % 8) hr
  · rw [show (128 : ℕ) = (4 * 4) * 8 by rfl, sum_range_mul_nat (4 * 4) 8 f,
      sum_range_mul_nat 4 4 (fun bc => ∑ r ∈ Finset.range 8, f (bc * 8 + r))]
    exact hsum_grid

/-! ## Part 6: Exact Unrounded Zero-Multiplier Affine Evaluation & Lossless Residual Accumulation -/

/-- Append bias column `b : Fin m → ℤ` as `[b_i, 0, 0, 0]` in a trailing `(B + 1)`-th 4-column block. -/
def extendWeightWithBias4 {m B : ℕ}
    (W : Matrix (Fin m) (Fin (4 * B)) ℤ) (b : Fin m → ℤ) :
    Matrix (Fin m) (Fin (4 * (B + 1))) ℤ :=
  Matrix.of fun i k =>
    if hk : k.val < 4 * B then W i ⟨k.val, hk⟩
    else if k.val = 4 * B then b i
    else 0

/-- Append right-operand unit row `[1, ..., 1]` followed by three zero rows `[0, ..., 0]` to match
the trailing 4-column bias block `[b_i, 0, 0, 0]`, requiring ONLY `[Zero R] [One R]` (`0` multiplications). -/
def extendInputWithUnitRow4 {R : Type*} [Zero R] [One R] {B n : ℕ}
    (X : Matrix (Fin (4 * B)) (Fin n) R) :
    Matrix (Fin (4 * (B + 1))) (Fin n) R :=
  Matrix.of fun k j =>
    if hk : k.val < 4 * B then X ⟨k.val, hk⟩ j
    else if k.val = 4 * B then 1
    else 0

/-- Offline compilation of `(W, b)` into a single `(B + 1)`-block resident `CompiledT4Plan`. -/
def compileT4AffinePlan {m B : ℕ} (fuel : ℕ)
    (W : Matrix (Fin m) (Fin (4 * B)) ℤ) (b : Fin m → ℤ) :
    CompiledT4Plan m (B + 1) :=
  compileT4Plan fuel (extendWeightWithBias4 W b)

/-- **Zero-Multiplier Unrounded Shared-T4 Affine Evaluator (`hornerT4Affine`):**
Typed strictly over `[AddCommGroup R] [One R]` (where `*` does not exist!), evaluating `W * X + b * 1^T`
in a single unrounded `hornerFoldTopDown` pass with zero general multiplications in `R`. -/
def hornerT4Affine {R : Type*} [AddCommGroup R] [One R] {m B n : ℕ}
    (plan : CompiledT4Plan m (B + 1)) (X : Matrix (Fin (4 * B)) (Fin n) R) :
    Matrix (Fin m) (Fin n) R :=
  hornerT4MatMul plan (extendInputWithUnitRow4 X)

/-- **Exact Unrounded Zero-Multiplier Affine Evaluation (`hornerT4Affine_exact`):**
Over every `[CommRing R]`, for any integer weight matrix `W` and integer bias vector `b` bounded in
magnitude by `2 ^ fuel`, the `[AddCommGroup R] [One R]` evaluator
`hornerT4Affine (compileT4AffinePlan fuel W b) X` equals `(W.map Int.cast * X) i j + (b i : R)`
identically at every entry `(i, j)` with zero intermediate rounding. -/
theorem hornerT4Affine_exact {R : Type*} [CommRing R] {m B n : ℕ}
    (fuel : ℕ) (W : Matrix (Fin m) (Fin (4 * B)) ℤ) (b : Fin m → ℤ)
    (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel)
    (hb : ∀ i, (b i).natAbs < 2 ^ fuel)
    (X : Matrix (Fin (4 * B)) (Fin n) R) (i : Fin m) (j : Fin n) :
    hornerT4Affine (compileT4AffinePlan fuel W b) X i j =
      (W.map (Int.cast : ℤ → R) * X) i j + (b i : R) := by
  have hpow_pos : 0 < 2 ^ fuel := Nat.pow_pos (by decide : 0 < 2)
  have hW_ext : ∀ r (k : Fin (4 * (B + 1))), (extendWeightWithBias4 W b r k).natAbs < 2 ^ fuel := by
    intro r k
    dsimp [extendWeightWithBias4]
    by_cases hk : k.val < 4 * B
    · rw [dif_pos hk]
      exact hW r ⟨k.val, hk⟩
    · rw [dif_neg hk]
      by_cases heq : k.val = 4 * B
      · rw [if_pos heq]
        exact hb r
      · rw [if_neg heq]
        simp [hpow_pos]
  unfold hornerT4Affine compileT4AffinePlan
  rw [hornerT4MatMul_exact fuel (extendWeightWithBias4 W b) hW_ext (extendInputWithUnitRow4 X) i j]
  simp only [Matrix.mul_apply, Matrix.map_apply]
  let e : Fin (4 * B + 4) ≃ Fin (4 * (B + 1)) := finCongr (by ring)
  rw [← Equiv.sum_comp e]
  rw [Fin.sum_univ_add]
  congr 1
  · apply Finset.sum_congr rfl
    intro k _
    have hk_val : (e (Fin.castAdd 4 k)).val = k.val := rfl
    have hk_lt : (e (Fin.castAdd 4 k)).val < 4 * B := by
      rw [hk_val]
      exact k.isLt
    dsimp [extendWeightWithBias4, extendInputWithUnitRow4]
    rw [dif_pos hk_lt, dif_pos hk_lt]
    rfl
  · rw [Fin.sum_univ_four]
    have hv0 : (e (Fin.natAdd (4 * B) 0)).val = 4 * B := rfl
    have hv1 : (e (Fin.natAdd (4 * B) 1)).val = 4 * B + 1 := rfl
    have hv2 : (e (Fin.natAdd (4 * B) 2)).val = 4 * B + 2 := rfl
    have hv3 : (e (Fin.natAdd (4 * B) 3)).val = 4 * B + 3 := rfl
    dsimp [extendWeightWithBias4, extendInputWithUnitRow4]
    simp only [hv0, hv1, hv2, hv3]
    have hn1 : ¬ (4 * B + 1 < 4 * B) := by omega
    have hn2 : ¬ (4 * B + 2 < 4 * B) := by omega
    have hn3 : ¬ (4 * B + 3 < 4 * B) := by omega
    simp [hn1, hn2, hn3]

/-- Multi-layer zero-multiplier residual-stream accumulator over `[AddCommGroup R] [One R]`:
starting from initial residual state `R0 : Matrix (Fin m) (Fin n) R`, accumulates `L` affine
`hornerT4Affine` layer outputs directly in `R` (such as `R = ℤ` representing an exact fixed-point
dyadic lattice `ℤ · 2^(-e)` with zero intermediate rounding) using zero general multiplications. -/
def hornerT4ResidualAccum {R : Type*} [AddCommGroup R] [One R] {m n : ℕ} :
    (L : ℕ) →
    (B : Fin L → ℕ) →
    Matrix (Fin m) (Fin n) R →
    ((ℓ : Fin L) → CompiledT4Plan m (B ℓ + 1)) →
    ((ℓ : Fin L) → Matrix (Fin (4 * B ℓ)) (Fin n) R) →
    Matrix (Fin m) (Fin n) R
  | 0, _, R_acc, _, _ => R_acc
  | L + 1, B, R_acc, plans, Xs =>
    let prev := hornerT4ResidualAccum L (fun ℓ => B ℓ.castSucc) R_acc
      (fun ℓ => plans ℓ.castSucc) (fun ℓ => Xs ℓ.castSucc)
    let lastIdx : Fin (L + 1) := Fin.last L
    Matrix.of fun i j => prev i j + hornerT4Affine (plans lastIdx) (Xs lastIdx) i j

/-- **Lossless Multi-Layer Zero-Multiplier Residual-Stream Accumulation (`hornerT4ResidualAccum_exact`):**
Over every `[CommRing R]` (in particular `R = ℤ` representing an exact dyadic lattice `ℤ · 2^(-266)`),
accumulating `L` unrounded `hornerT4Affine` layers onto `R0` equals the exact unrounded mathematical sum
`R0 i j + ∑ ℓ : Fin L, (((W ℓ).map Int.cast * X ℓ) i j + (b ℓ i : R))` with zero intermediate rounding loss. -/
theorem hornerT4ResidualAccum_exact {R : Type*} [CommRing R] {m n : ℕ}
    (L : ℕ) (B : Fin L → ℕ) (fuel : Fin L → ℕ)
    (R0 : Matrix (Fin m) (Fin n) R)
    (W : (ℓ : Fin L) → Matrix (Fin m) (Fin (4 * B ℓ)) ℤ)
    (b : (ℓ : Fin L) → Fin m → ℤ)
    (hW : ∀ (ℓ : Fin L) i k, (W ℓ i k).natAbs < 2 ^ fuel ℓ)
    (hb : ∀ (ℓ : Fin L) i, (b ℓ i).natAbs < 2 ^ fuel ℓ)
    (X : (ℓ : Fin L) → Matrix (Fin (4 * B ℓ)) (Fin n) R)
    (i : Fin m) (j : Fin n) :
    hornerT4ResidualAccum L B R0
        (fun ℓ => compileT4AffinePlan (fuel ℓ) (W ℓ) (b ℓ)) X i j =
      R0 i j + ∑ ℓ : Fin L, (((W ℓ).map (Int.cast : ℤ → R) * X ℓ) i j + (b ℓ i : R)) := by
  induction L with
  | zero =>
    simp [hornerT4ResidualAccum]
  | succ L ih =>
    simp only [hornerT4ResidualAccum, Matrix.of_apply]
    rw [ih (fun ℓ => B ℓ.castSucc) (fun ℓ => fuel ℓ.castSucc)
          (fun ℓ => W ℓ.castSucc) (fun ℓ => b ℓ.castSucc)
          (fun ℓ r k => hW ℓ.castSucc r k) (fun ℓ r => hb ℓ.castSucc r)
          (fun ℓ => X ℓ.castSucc),
        hornerT4Affine_exact (fuel (Fin.last L)) (W (Fin.last L)) (b (Fin.last L))
          (hW (Fin.last L)) (hb (Fin.last L)) (X (Fin.last L)) i j,
        Fin.sum_univ_castSucc, add_assoc]

/-! ## Part 7: `K`-Subpanel Partitioned `CSD-Horner-T5` Equivalence -/

/-- Global column index `s * (5 * B) + k` inside `Fin (S * (5 * B))` for subpanel `s : Fin S`
and intra-subpanel column `k : Fin (5 * B)`. -/
def subpanelCol5 {S B : ℕ} (s : Fin S) (k : Fin (5 * B)) : Fin (S * (5 * B)) :=
  ⟨s.val * (5 * B) + k.val, by
    have h1 : (s.val + 1) * (5 * B) ≤ S * (5 * B) := Nat.mul_le_mul_right (5 * B) s.isLt
    have h2 : s.val * (5 * B) + k.val < (s.val + 1) * (5 * B) := by
      calc s.val * (5 * B) + k.val < s.val * (5 * B) + (5 * B) := Nat.add_lt_add_left k.isLt _
        _ = (s.val + 1) * (5 * B) := by ring
    omega⟩

private theorem subpanel_div_lt {idx S M : ℕ} (hidx : idx < S * M) : idx / M < S := by
  by_contra hge
  have hle : S ≤ idx / M := Nat.le_of_not_lt hge
  have hm : S * M ≤ (idx / M) * M := Nat.mul_le_mul_right M hle
  have hd : (idx / M) * M ≤ idx := Nat.div_mul_le_self idx M
  omega

private theorem subpanel_mod_lt {idx S M : ℕ} (hidx : idx < S * M) : idx % M < M := by
  have hpos : 0 < M := by
    by_contra h
    have hz : M = 0 := by omega
    rw [hz, Nat.mul_zero] at hidx
    omega
  exact Nat.mod_lt idx hpos

/-- Bijection `Fin S × Fin (5 * B) ≃ Fin (S * (5 * B))` partitioning `S * (5 * B)` columns into
`S` contiguous subpanels of `5 * B` columns each. -/
def finSubpanelEquiv5 (S B : ℕ) : Fin S × Fin (5 * B) ≃ Fin (S * (5 * B)) where
  toFun sk := subpanelCol5 sk.1 sk.2
  invFun idx :=
    (⟨idx.val / (5 * B), by
      have hidx := idx.isLt
      by_contra hge
      have hle : S ≤ idx.val / (5 * B) := Nat.le_of_not_lt hge
      have hm : S * (5 * B) ≤ (idx.val / (5 * B)) * (5 * B) := Nat.mul_le_mul_right (5 * B) hle
      have hd : (idx.val / (5 * B)) * (5 * B) ≤ idx.val := Nat.div_mul_le_self idx.val (5 * B)
      omega⟩,
     ⟨idx.val % (5 * B), by
      have hidx : idx.val < S * (5 * B) := idx.isLt
      have hpos : 0 < 5 * B := by
        by_contra h
        have hz : 5 * B = 0 := by omega
        have hs0 : S * (5 * B) = 0 := by rw [hz, Nat.mul_zero]
        omega
      exact Nat.mod_lt idx.val hpos⟩)
  left_inv := by
    rintro ⟨⟨s, hs⟩, ⟨k, hk⟩⟩
    have hpos : 0 < 5 * B := by omega
    have hdiv : (s * (5 * B) + k) / (5 * B) = s := by
      rw [Nat.mul_comm s (5 * B), Nat.mul_add_div hpos,
        Nat.div_eq_zero_iff.mpr (Or.inr hk), add_zero]
    have hmod : (s * (5 * B) + k) % (5 * B) = k := by
      rw [Nat.mul_comm s (5 * B), Nat.mul_add_mod, Nat.mod_eq_of_lt hk]
    exact Prod.ext (Fin.ext hdiv) (Fin.ext hmod)
  right_inv := by
    rintro ⟨idx, hidx⟩
    ext
    dsimp [subpanelCol5]
    have h := Nat.div_add_mod idx (5 * B)
    linarith

/-- Extract subpanel `s : Fin S` (`m × (5 * B)`) from a full `m × (S * (5 * B))` weight matrix. -/
def subpanelWeights5 {m S B : ℕ}
    (W : Matrix (Fin m) (Fin (S * (5 * B))) ℤ) (s : Fin S) :
    Matrix (Fin m) (Fin (5 * B)) ℤ :=
  Matrix.of fun i k => W i (subpanelCol5 s k)

/-- Extract subpanel `s : Fin S` (`(5 * B) × n`) from a full `(S * (5 * B)) × n` right-operand matrix. -/
def subpanelInput5 {R : Type*} {S B n : ℕ}
    (X : Matrix (Fin (S * (5 * B))) (Fin n) R) (s : Fin S) :
    Matrix (Fin (5 * B)) (Fin n) R :=
  Matrix.of fun k j => X (subpanelCol5 s k) j

/-- Compile an `m × (S * (5 * B))` integer weight matrix into `S` subpanel `CompiledT5Plan`s. -/
def compileT5SubpanelPlans {m S B : ℕ} (fuel : ℕ)
    (W : Matrix (Fin m) (Fin (S * (5 * B))) ℤ) (s : Fin S) :
    CompiledT5Plan m B :=
  compileT5Plan fuel (subpanelWeights5 W s)

/-- **Subpanel-Partitioned Zero-Multiplier `CSD-Horner-T5` Matrix Product (`hornerT5SubpanelMatMul`):**
Typed strictly over `[AddCommGroup R]` (`0` multiplications in `R`): builds each subpanel's 243-entry
5-column shared ternary table independently, sums per-plane table lookups across all `S` subpanels,
and executes **one** final `hornerFoldTopDown` pass across bit-planes. -/
def hornerT5SubpanelMatMul {R : Type*} [AddCommGroup R] {m S B n : ℕ}
    (numPlanes : ℕ) (plans : Fin S → CompiledT5Plan m B)
    (X : Matrix (Fin (S * (5 * B))) (Fin n) R) :
    Matrix (Fin m) (Fin n) R :=
  let subTables : Fin S → Fin n → Fin B → Fin 243 → R :=
    fun s => prepareSharedT5Tables (subpanelInput5 X s)
  Matrix.of fun i j =>
    hornerFoldTopDown
      (fun p => ∑ s : Fin S, ∑ b : Fin B, lookupT5 (subTables s j b) ((plans s).codes i p b))
      numPlanes
      0

/-- **Exact `K`-Subpanel Partitioned `CSD-Horner-T5` Equivalence (`hornerT5Subpanel_exact`):**
When an inner dimension of `S * (5 * B)` columns is partitioned into `S` subpanels of `5 * B` columns
each, building each subpanel's 5-column shared ternary table independently over `[AddCommGroup R]`,
summing per-plane lookups across all `S` subpanels in `R`, and executing one final `hornerFoldTopDown`
pass uses zero multiplications in `R` and equals the full `(W.map Int.cast * X) i j` matrix product
over `[CommRing R]`. -/
theorem hornerT5Subpanel_exact {R : Type*} [CommRing R] {m S B n : ℕ}
    (fuel : ℕ) (W : Matrix (Fin m) (Fin (S * (5 * B))) ℤ)
    (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel)
    (X : Matrix (Fin (S * (5 * B))) (Fin n) R) (i : Fin m) (j : Fin n) :
    hornerT5SubpanelMatMul (fuel + 1) (compileT5SubpanelPlans fuel W) X i j =
      (W.map (Int.cast : ℤ → R) * X) i j := by
  simp only [hornerT5SubpanelMatMul, Matrix.of_apply, hornerFoldTopDown_eq_sum, mul_zero, zero_add]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  have hsub : ∀ s : Fin S,
      (∑ p ∈ Finset.range (fuel + 1),
        ∑ b : Fin B,
          (2 : R) ^ p *
            lookupT5 (prepareSharedT5Tables (subpanelInput5 X s) j b)
              ((compileT5SubpanelPlans fuel W s).codes i p b)) =
      ∑ k : Fin (5 * B), (W i (subpanelCol5 s k) : R) * X (subpanelCol5 s k) j := by
    intro s
    have hWs : ∀ r k, (subpanelWeights5 W s r k).natAbs < 2 ^ fuel :=
      fun r k => hW r (subpanelCol5 s k)
    have hex := hornerT5MatMul_exact fuel (subpanelWeights5 W s) hWs (subpanelInput5 X s) i j
    simp only [hornerT5MatMul, Matrix.of_apply, hornerFoldTopDown_eq_sum, mul_zero, zero_add,
      compileT5Plan, Matrix.mul_apply, Matrix.map_apply, subpanelWeights5, subpanelInput5] at hex
    simp_rw [← Finset.mul_sum]
    simpa [compileT5SubpanelPlans, compileT5Plan, subpanelWeights5, subpanelInput5] using hex
  simp_rw [hsub]
  rw [Matrix.mul_apply]
  simp only [Matrix.map_apply]
  calc
    (∑ s : Fin S, ∑ k : Fin (5 * B), (W i (subpanelCol5 s k) : R) * X (subpanelCol5 s k) j) =
      ∑ sk : Fin S × Fin (5 * B),
        (W i (subpanelCol5 sk.1 sk.2) : R) * X (subpanelCol5 sk.1 sk.2) j :=
      (Fintype.sum_prod_type
        (fun sk : Fin S × Fin (5 * B) =>
          (W i (subpanelCol5 sk.1 sk.2) : R) * X (subpanelCol5 sk.1 sk.2) j)).symm
    _ = ∑ idx : Fin (S * (5 * B)), (W i idx : R) * X idx j :=
      Fintype.sum_equiv (finSubpanelEquiv5 S B)
        (fun sk => (W i (subpanelCol5 sk.1 sk.2) : R) * X (subpanelCol5 sk.1 sk.2) j)
        (fun idx => (W i idx : R) * X idx j)
        (fun _ => rfl)

/-! ## Part 8: Canonical NAF Sparsity & Counted Zero-Multiplier Shared-`T5` Horner Sub-Schoolbook Circuits -/

open PaperProofs.HyperplaneIncidence

private theorem isNonAdjacent_of_cons_zero :
    ∀ rest : List Trit, IsNonAdjacent (.zero :: rest) → IsNonAdjacent rest
  | [], _ => trivial
  | [_], _ => trivial
  | _ :: _ :: _, h => h.2

private theorem countP_nonadjacent_le_aux :
    ∀ n : ℕ, ∀ ts : List Trit, ts.length = n → IsNonAdjacent ts →
      ts.countP (fun t => t != Trit.zero) ≤ (n + 1) / 2 := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro ts hlen hna
    match ts with
    | [] =>
      subst hlen
      decide
    | [t] =>
      subst hlen
      cases t <;> decide
    | t₁ :: t₂ :: rest =>
      have hn : rest.length + 2 = n := by simpa using hlen
      subst hn
      rcases hna with ⟨h0 | h0, htail⟩
      · subst h0
        have h1 := ih (rest.length + 1) (by omega) (t₂ :: rest) (by simp) htail
        rw [List.countP_cons]
        have hz : (Trit.zero != Trit.zero) = false := rfl
        rw [hz]
        simpa using le_trans h1 (Nat.div_le_div_right (by omega))
      · subst h0
        have hrest_na : IsNonAdjacent rest := isNonAdjacent_of_cons_zero rest htail
        have h1 := ih rest.length (by omega) rest rfl hrest_na
        simp only [List.countP_cons]
        have hz : (Trit.zero != Trit.zero) = false := rfl
        rw [hz]
        cases hne : (t₁ != Trit.zero) <;> simp <;> omega

/-- **Unconditional Canonical Non-Adjacent Form Existence-Uniqueness, Sparsity, and Byte-Width
5-Column Ternary Code Packing (`nafRecode_existsUnique_and_hamming_le`):**
1. For every `fuel : ℕ` and signed integer `n : ℤ` with `n.natAbs < 2 ^ fuel`, there exists a
   **unique** length-`(fuel + 1)` non-adjacent signed-ternary expansion `ts : List Trit` whose
   addition-only evaluation `nafEval ts` equals `n` (`ts = nafRecode fuel n`), and its nonzero
   trit count satisfies `(nafRecode fuel n).countP (· != .zero) ≤ (fuel + 2) / 2`.
2. Five-column signed radix-3 coding `t5Code` injects `Trit^5` (`243 < 2^8`) into `[-121, 121]`,
   packing five bit-plane columns per single-byte shifted index `(t5Code ... + 121).toNat < 243`. -/
theorem nafRecode_existsUnique_and_hamming_le :
    (∀ (fuel : ℕ) (n : ℤ), n.natAbs < 2 ^ fuel →
      (∃! ts : List Trit, ts.length = fuel + 1 ∧ IsNonAdjacent ts ∧ nafEval ts = n) ∧
      (nafRecode fuel n).countP (fun t => t != Trit.zero) ≤ (fuel + 2) / 2) ∧
    Function.Injective
      (fun t : Trit × Trit × Trit × Trit × Trit =>
        t5Code t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2) ∧
    (∀ t0 t1 t2 t3 t4 : Trit,
      0 ≤ t5Code t0 t1 t2 t3 t4 + 121 ∧
      (t5Code t0 t1 t2 t3 t4 + 121).toNat < 243 ∧
      243 < 2 ^ 8) := by
  refine ⟨?_, t5Code_injective, ?_⟩
  · intro fuel n hbound
    refine ⟨⟨nafRecode fuel n,
      ⟨length_nafRecode fuel n, naf_nonadjacent fuel n, nafEval_recode_exact fuel n hbound⟩,
      fun ts hts => nafRecode_unique fuel n ts hts.1 hts.2.1 hts.2.2⟩, ?_⟩
    have hc := countP_nonadjacent_le_aux (fuel + 1) (nafRecode fuel n)
      (length_nafRecode fuel n) (naf_nonadjacent fuel n)
    simpa [Nat.add_assoc] using hc
  · intro t0 t1 t2 t3 t4
    obtain ⟨h0, hlt, _, _, _⟩ := t5Code_shifted_digits t0 t1 t2 t3 t4
    exact ⟨h0, hlt, by decide⟩

private def t5Step1 : (Fin 5 ⊕ Fin 5) → AddOp (Fin 5) :=
  Sum.elim
    (fun c => .copy c)
    (fun d =>
      if d.val = 0 then .zero
      else if d.val = 1 then .copy 0
      else if d.val = 2 then .sub 1 0
      else if d.val = 3 then .copy 1
      else .add 1 0)

private def t5Step2 : (Fin 5 ⊕ Fin 14) → AddOp (Fin 5 ⊕ Fin 5) :=
  Sum.elim
    (fun c => .copy (.inl c))
    (fun d =>
      if hd : d.val < 5 then .copy (.inr ⟨d.val, hd⟩)
      else if _ : d.val < 9 then .sub (.inl 2) (.inr ⟨9 - d.val, by omega⟩)
      else if d.val = 9 then .copy (.inl 2)
      else .add (.inl 2) (.inr ⟨d.val - 9, by omega⟩))

private def t5Step3 : (Fin 5 ⊕ Fin 41) → AddOp (Fin 5 ⊕ Fin 14) :=
  Sum.elim
    (fun c => .copy (.inl c))
    (fun d =>
      if hd : d.val < 14 then .copy (.inr ⟨d.val, hd⟩)
      else if _ : d.val < 27 then .sub (.inl 3) (.inr ⟨27 - d.val, by omega⟩)
      else if d.val = 27 then .copy (.inl 3)
      else .add (.inl 3) (.inr ⟨d.val - 27, by omega⟩))

private def t5Step4 : Fin 122 → AddOp (Fin 5 ⊕ Fin 41) :=
  fun d =>
    if hd : d.val < 41 then .copy (.inr ⟨d.val, hd⟩)
    else if _ : d.val < 81 then .sub (.inl 4) (.inr ⟨81 - d.val, by omega⟩)
    else if d.val = 81 then .copy (.inl 4)
    else .add (.inl 4) (.inr ⟨d.val - 81, by omega⟩)

private def t5Step5 : Fin 243 → AddOp (Fin 122) :=
  fun idx =>
    if _ : idx.val < 121 then .neg ⟨121 - idx.val, by omega⟩
    else .copy ⟨idx.val - 121, by omega⟩

/-- 116-addition, 121-negation single-block `AddCircuit (Fin 5) (Fin 243)` constructing all 243
entries of `buildT5Table (v 0) (v 1) (v 2) (v 3) (v 4)` via hierarchical power-of-3 prefix tables
(`0..4`, `0..13`, `0..40`, `0..121`, and signed mirror `-121..121`). -/
private def t5SingleBlockCircuit : AddCircuit (Fin 5) (Fin 243) :=
  .step inferInstance t5Step1
    (.step inferInstance t5Step2
      (.step inferInstance t5Step3
        (.step inferInstance t5Step4
          (.step inferInstance t5Step5 (.id (Fin 243))))))

private theorem t5SingleBlockCircuit_counts :
    t5SingleBlockCircuit.adds = 116 ∧ t5SingleBlockCircuit.negs = 121 := by
  have ha1 : ((Finset.univ : Finset (Fin 5 ⊕ Fin 5)).filter (fun w => (t5Step1 w).isAdd = true)).card = 2 := by
    decide
  have ha2 : ((Finset.univ : Finset (Fin 5 ⊕ Fin 14)).filter (fun w => (t5Step2 w).isAdd = true)).card = 8 := by
    decide
  have ha3 : ((Finset.univ : Finset (Fin 5 ⊕ Fin 41)).filter (fun w => (t5Step3 w).isAdd = true)).card = 26 := by
    have hmap :
        ((Finset.univ : Finset (Fin 5 ⊕ Fin 41)).filter (fun w => (t5Step3 w).isAdd = true)) =
        ((Finset.univ : Finset (Fin 41)).filter (fun d => 14 ≤ d.val ∧ d.val ≠ 27)).map
          ⟨Sum.inr, Sum.inr_injective⟩ := by
      ext w
      rw [Finset.mem_filter, Finset.mem_map]
      rcases w with c | d
      · simp [t5Step3, AddOp.isAdd]
      · simp only [Finset.mem_univ, true_and, Finset.mem_filter,
          Function.Embedding.coeFn_mk, Sum.inr.injEq, exists_eq_right]
        dsimp only [t5Step3, Sum.elim_inr]
        by_cases h14 : d.val < 14
        · rw [dif_pos h14]; simp [AddOp.isAdd]; omega
        · rw [dif_neg h14]
          by_cases h27 : d.val < 27
          · rw [dif_pos h27]; simp [AddOp.isAdd]; omega
          · rw [dif_neg h27]
            by_cases heq : d.val = 27 <;> simp [heq, AddOp.isAdd] <;> omega
    rw [hmap, Finset.card_map]
    decide
  have ha4 : ((Finset.univ : Finset (Fin 122)).filter (fun d => (t5Step4 d).isAdd = true)).card = 80 := by
    have hpred :
        ((Finset.univ : Finset (Fin 122)).filter (fun d => (t5Step4 d).isAdd = true)) =
        ((Finset.univ : Finset (Fin 122)).filter (fun d => 41 ≤ d.val ∧ d.val ≠ 81)) := by
      ext d
      rw [Finset.mem_filter, Finset.mem_filter]
      simp only [Finset.mem_univ, true_and]
      dsimp only [t5Step4]
      by_cases h41 : d.val < 41
      · rw [dif_pos h41]; simp [AddOp.isAdd]; omega
      · rw [dif_neg h41]
        by_cases h81 : d.val < 81
        · rw [dif_pos h81]; simp [AddOp.isAdd]; omega
        · rw [dif_neg h81]
          by_cases heq : d.val = 81 <;> simp [heq, AddOp.isAdd] <;> omega
    rw [hpred]
    decide
  have ha5 : ((Finset.univ : Finset (Fin 243)).filter (fun idx => (t5Step5 idx).isAdd = true)) = ∅ := by
    rw [Finset.filter_eq_empty_iff]
    intro idx _
    dsimp [t5Step5]
    split_ifs <;> exact Bool.false_ne_true
  have hn1 : ((Finset.univ : Finset (Fin 5 ⊕ Fin 5)).filter (fun w => (t5Step1 w).isNeg = true)) = ∅ := by
    rw [Finset.filter_eq_empty_iff]
    rintro (c | d) _
    · exact Bool.false_ne_true
    · dsimp [t5Step1]; split_ifs <;> exact Bool.false_ne_true
  have hn2 : ((Finset.univ : Finset (Fin 5 ⊕ Fin 14)).filter (fun w => (t5Step2 w).isNeg = true)) = ∅ := by
    rw [Finset.filter_eq_empty_iff]
    rintro (c | d) _
    · exact Bool.false_ne_true
    · dsimp [t5Step2]; split_ifs <;> exact Bool.false_ne_true
  have hn3 : ((Finset.univ : Finset (Fin 5 ⊕ Fin 41)).filter (fun w => (t5Step3 w).isNeg = true)) = ∅ := by
    rw [Finset.filter_eq_empty_iff]
    rintro (c | d) _
    · exact Bool.false_ne_true
    · dsimp [t5Step3]; split_ifs <;> exact Bool.false_ne_true
  have hn4 : ((Finset.univ : Finset (Fin 122)).filter (fun d => (t5Step4 d).isNeg = true)) = ∅ := by
    rw [Finset.filter_eq_empty_iff]
    intro d _
    dsimp [t5Step4]; split_ifs <;> exact Bool.false_ne_true
  have hn5 : ((Finset.univ : Finset (Fin 243)).filter (fun idx => (t5Step5 idx).isNeg = true)).card = 121 := by
    have hmap :
        ((Finset.univ : Finset (Fin 243)).filter (fun idx => (t5Step5 idx).isNeg = true)) =
        (Finset.univ : Finset (Fin 121)).map ⟨Fin.castLE (by decide), Fin.castLE_injective _⟩ := by
      ext idx
      rw [Finset.mem_filter, Finset.mem_map]
      simp only [Finset.mem_univ, true_and, Function.Embedding.coeFn_mk]
      dsimp only [t5Step5]
      by_cases hlt : idx.val < 121
      · rw [dif_pos hlt]
        simp only [AddOp.isNeg, true_iff]
        exact ⟨⟨idx.val, hlt⟩, Fin.ext rfl⟩
      · rw [dif_neg hlt]
        simp only [AddOp.isNeg, Bool.false_eq_true, false_iff]
        rintro ⟨a, ha⟩
        have : a.val = idx.val := congrArg Fin.val ha
        omega
    rw [hmap, Finset.card_map, Finset.card_univ, Fintype.card_fin]
  refine ⟨?_, ?_⟩
  · simp only [t5SingleBlockCircuit, AddCircuit.adds, ha1, ha2, ha3, ha4, ha5, Finset.card_empty]
  · simp only [t5SingleBlockCircuit, AddCircuit.negs, hn1, hn2, hn3, hn4, hn5, Finset.card_empty]

private theorem pair01_rev_neg {R : Type*} [AddCommGroup R] (a b : R) (k : Fin 9) :
    pair01 a b ⟨8 - k.val, by omega⟩ = -pair01 a b k := by
  fin_cases k <;> simp [pair01] <;> abel

private theorem singleTritTable_rev_neg {R : Type*} [AddCommGroup R] (a : R) (k : Fin 3) :
    singleTritTable a ⟨2 - k.val, by omega⟩ = -singleTritTable a k := by
  fin_cases k <;> simp [singleTritTable]

private theorem t5SingleBlockCircuit_eval_exact {R : Type*} [AddCommGroup R]
    (v : Fin 5 → R) (idx : Fin 243) :
    t5SingleBlockCircuit.eval v idx =
      buildT5Table (v 0) (v 1) (v 2) (v 3) (v 4) idx := by
  let e1 : Fin 5 ⊕ Fin 5 → R := fun w => (t5Step1 w).eval v
  let e2 : Fin 5 ⊕ Fin 14 → R := fun w => (t5Step2 w).eval e1
  let e3 : Fin 5 ⊕ Fin 41 → R := fun w => (t5Step3 w).eval e2
  let e4 : Fin 122 → R := fun w => (t5Step4 w).eval e3
  have he1_in : ∀ c : Fin 5, e1 (.inl c) = v c := fun _ => rfl
  have he1_val : ∀ d : Fin 5, e1 (.inr d) = pair01 (v 0) (v 1) ⟨d.val + 4, by omega⟩ := by
    intro d
    fin_cases d <;> simp [e1, t5Step1, AddOp.eval, pair01, add_comm]
  have he2_in : ∀ c : Fin 5, e2 (.inl c) = v c := fun _ => rfl
  have he2_val : ∀ d : Fin 14,
      e2 (.inr d) =
        pair01 (v 0) (v 1) ⟨(d.val + 13) % 9, Nat.mod_lt _ (by decide)⟩ +
        singleTritTable (v 2) ⟨((d.val + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ := by
    intro d
    dsimp only [e2, t5Step2, Sum.elim_inr]
    by_cases h5 : d.val < 5
    · rw [dif_pos h5]
      simp only [AddOp.eval, he1_val]
      have hm : (d.val + 13) % 9 = d.val + 4 := by omega
      have hq : ((d.val + 13) / 9) % 3 = 1 := by omega
      have hp : (⟨(d.val + 13) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) = ⟨d.val + 4, by omega⟩ :=
        Fin.ext hm
      have hs : (⟨((d.val + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3) = ⟨1, by decide⟩ :=
        Fin.ext hq
      rw [hp, hs]; simp [singleTritTable]
    · rw [dif_neg h5]
      by_cases h9 : d.val < 9
      · rw [dif_pos h9]
        simp only [AddOp.eval, he1_in, he1_val]
        have hm : 8 - ((d.val + 13) % 9) = (9 - d.val) + 4 := by omega
        have hq : ((d.val + 13) / 9) % 3 = 2 := by omega
        have hp := pair01_rev_neg (v 0) (v 1) ⟨(d.val + 13) % 9, Nat.mod_lt _ (by decide)⟩
        have hfin : (⟨8 - ((d.val + 13) % 9), by omega⟩ : Fin 9) = ⟨(9 - d.val) + 4, by omega⟩ :=
          Fin.ext hm
        rw [hfin] at hp
        have hs : (⟨((d.val + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3) = ⟨2, by decide⟩ :=
          Fin.ext hq
        rw [hp, hs]; simp [singleTritTable]; abel
      · rw [dif_neg h9]
        by_cases heq : d.val = 9
        · rw [if_pos heq]
          simp only [AddOp.eval, he1_in, heq]
          simp [pair01, singleTritTable]
        · rw [if_neg heq]
          simp only [AddOp.eval, he1_in, he1_val]
          have hm : (d.val + 13) % 9 = (d.val - 9) + 4 := by omega
          have hq : ((d.val + 13) / 9) % 3 = 2 := by omega
          have hp : (⟨(d.val + 13) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) = ⟨(d.val - 9) + 4, by omega⟩ :=
            Fin.ext hm
          have hs : (⟨((d.val + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3) = ⟨2, by decide⟩ :=
            Fin.ext hq
          rw [hp, hs]; simp [singleTritTable]; abel
  have he3_in : ∀ c : Fin 5, e3 (.inl c) = v c := fun _ => rfl
  have hpair_decomp : ∀ (a b : R) (k : Fin 9),
      singleTritTable a ⟨k.val % 3, Nat.mod_lt _ (by decide)⟩ +
        singleTritTable b ⟨k.val / 3, by omega⟩ = pair01 a b k := by
    intro a b k
    fin_cases k <;> simp [singleTritTable, pair01] <;> abel
  have he3_val : ∀ d : Fin 41,
      e3 (.inr d) =
        pair01 (v 0) (v 1) ⟨(d.val + 40) % 9, Nat.mod_lt _ (by decide)⟩ +
        pair01 (v 2) (v 3) ⟨((d.val + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩ := by
    intro d
    dsimp only [e3, t5Step3, Sum.elim_inr]
    by_cases h14 : d.val < 14
    · rw [dif_pos h14]
      simp only [AddOp.eval, he2_val]
      have hm : (d.val + 13) % 9 = (d.val + 40) % 9 := by omega
      have hq1 : ((d.val + 13) / 9) % 3 = (((d.val + 40) / 9) % 9) % 3 := by omega
      have hq2 : (((d.val + 40) / 9) % 9) / 3 = 1 := by omega
      rw [← hpair_decomp (v 2) (v 3) ⟨((d.val + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩]
      have hp : (⟨(d.val + 13) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
          ⟨(d.val + 40) % 9, Nat.mod_lt _ (by decide)⟩ := Fin.ext hm
      have hs1 : (⟨((d.val + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3) =
          ⟨(((d.val + 40) / 9) % 9) % 3, Nat.mod_lt _ (by decide)⟩ := Fin.ext hq1
      have hs2 : (⟨(((d.val + 40) / 9) % 9) / 3, by omega⟩ : Fin 3) = ⟨1, by decide⟩ := Fin.ext hq2
      rw [hp, hs1, hs2]; simp [singleTritTable]
    · rw [dif_neg h14]
      by_cases h27 : d.val < 27
      · rw [dif_pos h27]
        simp only [AddOp.eval, he2_in, he2_val]
        have hm : ((27 - d.val) + 13) % 9 = 8 - ((d.val + 40) % 9) := by omega
        have hq1 : (((27 - d.val) + 13) / 9) % 3 = 2 - ((((d.val + 40) / 9) % 9) % 3) := by omega
        have hq2 : (((d.val + 40) / 9) % 9) / 3 = 2 := by omega
        rw [← hpair_decomp (v 2) (v 3) ⟨((d.val + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩]
        have hp := pair01_rev_neg (v 0) (v 1) ⟨(d.val + 40) % 9, Nat.mod_lt _ (by decide)⟩
        have hfin : (⟨((27 - d.val) + 13) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
            ⟨8 - ((d.val + 40) % 9), by omega⟩ := Fin.ext hm
        have hs := singleTritTable_rev_neg (v 2) ⟨(((d.val + 40) / 9) % 9) % 3, Nat.mod_lt _ (by decide)⟩
        have hs1 : (⟨(((27 - d.val) + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3) =
            ⟨2 - ((((d.val + 40) / 9) % 9) % 3), by omega⟩ := Fin.ext hq1
        have hs2 : (⟨(((d.val + 40) / 9) % 9) / 3, by omega⟩ : Fin 3) = ⟨2, by decide⟩ := Fin.ext hq2
        rw [hfin, hp, hs1, hs, hs2]; simp [singleTritTable]; abel
      · rw [dif_neg h27]
        by_cases heq : d.val = 27
        · rw [if_pos heq]
          simp only [AddOp.eval, he2_in, heq]
          simp [pair01]
        · rw [if_neg heq]
          simp only [AddOp.eval, he2_in, he2_val]
          have hm : ((d.val - 27) + 13) % 9 = (d.val + 40) % 9 := by omega
          have hq1 : (((d.val - 27) + 13) / 9) % 3 = (((d.val + 40) / 9) % 9) % 3 := by omega
          have hq2 : (((d.val + 40) / 9) % 9) / 3 = 2 := by omega
          rw [← hpair_decomp (v 2) (v 3) ⟨((d.val + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩]
          have hp : (⟨((d.val - 27) + 13) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
              ⟨(d.val + 40) % 9, Nat.mod_lt _ (by decide)⟩ := Fin.ext hm
          have hs1 : (⟨(((d.val - 27) + 13) / 9) % 3, Nat.mod_lt _ (by decide)⟩ : Fin 3) =
              ⟨(((d.val + 40) / 9) % 9) % 3, Nat.mod_lt _ (by decide)⟩ := Fin.ext hq1
          have hs2 : (⟨(((d.val + 40) / 9) % 9) / 3, by omega⟩ : Fin 3) = ⟨2, by decide⟩ := Fin.ext hq2
          rw [hp, hs1, hs2]; simp [singleTritTable]; abel
  have he4_val : ∀ d : Fin 122,
      e4 d = buildT5Table (v 0) (v 1) (v 2) (v 3) (v 4) ⟨d.val + 121, by omega⟩ := by
    intro d
    dsimp only [e4, t5Step4, buildT5Table]
    by_cases h41 : d.val < 41
    · rw [dif_pos h41]
      simp only [AddOp.eval, he3_val]
      have hm1 : (d.val + 40) % 9 = (d.val + 121) % 9 := by omega
      have hm2 : ((d.val + 40) / 9) % 9 = ((d.val + 121) / 9) % 9 := by omega
      have hm3 : (d.val + 121) / 81 = 1 := by omega
      have hp1 : (⟨(d.val + 40) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
          ⟨(d.val + 121) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ := Fin.ext hm1
      have hp2 : (⟨((d.val + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
          ⟨((d.val + 121) / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ := Fin.ext hm2
      have hs3 : (⟨(d.val + 121) / 81, by omega⟩ : Fin 3) = ⟨1, by decide⟩ := Fin.ext hm3
      rw [hp1, hp2, hs3]; simp [singleTritTable]
    · rw [dif_neg h41]
      by_cases h81 : d.val < 81
      · rw [dif_pos h81]
        simp only [AddOp.eval, he3_in, he3_val]
        have hm1 : ((81 - d.val) + 40) % 9 = 8 - ((d.val + 121) % 9) := by omega
        have hm2 : (((81 - d.val) + 40) / 9) % 9 = 8 - (((d.val + 121) / 9) % 9) := by omega
        have hm3 : (d.val + 121) / 81 = 2 := by omega
        have hr1 := pair01_rev_neg (v 0) (v 1) ⟨(d.val + 121) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩
        have hr2 := pair01_rev_neg (v 2) (v 3) ⟨((d.val + 121) / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩
        have hp1 : (⟨((81 - d.val) + 40) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
            ⟨8 - ((d.val + 121) % 9), by omega⟩ := Fin.ext hm1
        have hp2 : (⟨(((81 - d.val) + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
            ⟨8 - (((d.val + 121) / 9) % 9), by omega⟩ := Fin.ext hm2
        have hs3 : (⟨(d.val + 121) / 81, by omega⟩ : Fin 3) = ⟨2, by decide⟩ := Fin.ext hm3
        rw [hp1, hp2, hr1, hr2, hs3]; simp [singleTritTable]; abel
      · rw [dif_neg h81]
        by_cases heq : d.val = 81
        · rw [if_pos heq]
          simp only [AddOp.eval, he3_in, heq]
          simp [pair01, singleTritTable]
        · rw [if_neg heq]
          simp only [AddOp.eval, he3_in, he3_val]
          have hm1 : ((d.val - 81) + 40) % 9 = (d.val + 121) % 9 := by omega
          have hm2 : (((d.val - 81) + 40) / 9) % 9 = ((d.val + 121) / 9) % 9 := by omega
          have hm3 : (d.val + 121) / 81 = 2 := by omega
          have hp1 : (⟨((d.val - 81) + 40) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
              ⟨(d.val + 121) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ := Fin.ext hm1
          have hp2 : (⟨(((d.val - 81) + 40) / 9) % 9, Nat.mod_lt _ (by decide)⟩ : Fin 9) =
              ⟨((d.val + 121) / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ := Fin.ext hm2
          have hs3 : (⟨(d.val + 121) / 81, by omega⟩ : Fin 3) = ⟨2, by decide⟩ := Fin.ext hm3
          rw [hp1, hp2, hs3]; simp [singleTritTable]; abel
  change (t5Step5 idx).eval e4 = _
  dsimp only [t5Step5]
  by_cases hlt : idx.val < 121
  · rw [dif_pos hlt]
    simp only [AddOp.eval, he4_val, buildT5Table]
    have hm1 : ((121 - idx.val) + 121) % 9 = 8 - (idx.val % 9) := by omega
    have hm2 : (((121 - idx.val) + 121) / 9) % 9 = 8 - ((idx.val / 9) % 9) := by omega
    have hm3 : ((121 - idx.val) + 121) / 81 = 2 - (idx.val / 81) := by omega
    have hr1 := pair01_rev_neg (v 0) (v 1) ⟨idx.val % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩
    have hr2 := pair01_rev_neg (v 2) (v 3) ⟨(idx.val / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩
    have hr3 := singleTritTable_rev_neg (v 4) ⟨idx.val / 81, Nat.div_lt_of_lt_mul idx.isLt⟩
    have hp1 : (⟨((121 - idx.val) + 121) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ : Fin 9) =
        ⟨8 - (idx.val % 9), by omega⟩ := Fin.ext hm1
    have hp2 : (⟨(((121 - idx.val) + 121) / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ : Fin 9) =
        ⟨8 - ((idx.val / 9) % 9), by omega⟩ := Fin.ext hm2
    have hs3 : (⟨((121 - idx.val) + 121) / 81, by omega⟩ : Fin 3) =
        ⟨2 - (idx.val / 81), by omega⟩ := Fin.ext hm3
    rw [hp1, hp2, hs3, hr1, hr2, hr3]; abel
  · rw [dif_neg hlt]
    simp only [AddOp.eval, he4_val]
    congr 1
    apply Fin.ext
    dsimp only
    omega

private def hornerStepCircuit (I : Type) [Fintype I] :
    (k : ℕ) → AddCircuit (I × (Unit ⊕ Fin k)) I
  | 0 => AddCircuit.copyLayer (fun i => (i, .inl ()))
  | k + 1 =>
    let dblLayer : (I × (Unit ⊕ Fin (k + 1))) → AddOp (I × (Unit ⊕ Fin (k + 1))) :=
      fun iw =>
        match iw.2 with
        | .inl () => .add (iw.1, .inl ()) (iw.1, .inl ())
        | .inr p => .copy (iw.1, .inr p)
    let addPlaneLayer : (I × (Unit ⊕ Fin k)) → AddOp (I × (Unit ⊕ Fin (k + 1))) :=
      fun iw =>
        match iw.2 with
        | .inl () => .add (iw.1, .inl ()) (iw.1, .inr (Fin.last k))
        | .inr p => .copy (iw.1, .inr p.castSucc)
    .step inferInstance dblLayer (.step inferInstance addPlaneLayer (hornerStepCircuit I k))

private theorem eval_hornerStepCircuit {R : Type*} [AddCommGroup R] (I : Type) [Fintype I] :
    ∀ (k : ℕ) (acc : I → R) (plane : I → ℕ → R) (i : I),
      (hornerStepCircuit I k).eval
        (fun iw => match iw.2 with | .inl () => acc iw.1 | .inr p => plane iw.1 p.val) i =
      hornerFoldTopDown (plane i) k (acc i)
  | 0, acc, plane, i => rfl
  | k + 1, acc, plane, i => by
    simp only [hornerStepCircuit, AddCircuit.eval, hornerFoldTopDown]
    have ih := eval_hornerStepCircuit I k
      (fun i' => (acc i' + acc i') + plane i' k) plane i
    rw [← ih]
    congr 1
    funext ⟨i', w⟩
    cases w <;> simp [AddOp.eval]

private theorem counts_hornerStepCircuit (I : Type) [Fintype I] :
    ∀ k : ℕ,
      (hornerStepCircuit I k).adds = Fintype.card I * (2 * k) ∧
      (hornerStepCircuit I k).negs = 0
  | 0 => by simp [hornerStepCircuit]
  | k + 1 => by
    obtain ⟨iha, ihn⟩ := counts_hornerStepCircuit I k
    simp only [hornerStepCircuit, AddCircuit.adds, AddCircuit.negs, iha, ihn]
    have hcard1 : ∀ (m : ℕ)
        (L : (I × (Unit ⊕ Fin m)) → AddOp (I × (Unit ⊕ Fin (k + 1))))
        (hL : ∀ iw : I × (Unit ⊕ Fin m), (L iw).isAdd = true ↔ iw.2 = .inl ()),
        ((Finset.univ : Finset (I × (Unit ⊕ Fin m))).filter
          (fun iw => (L iw).isAdd = true)).card = Fintype.card I := by
      intro m L hL
      have hmap :
          ((Finset.univ : Finset (I × (Unit ⊕ Fin m))).filter
            (fun iw => (L iw).isAdd = true)) =
          (Finset.univ : Finset I).map
            ⟨fun i => (i, Sum.inl ()), by intro a b h; exact (Prod.mk.inj h).1⟩ := by
        ext ⟨i, w⟩
        rw [Finset.mem_filter, Finset.mem_map]
        cases w with
        | inl u =>
          cases u
          simp only [Finset.mem_univ, true_and, hL, true_iff]
          exact ⟨i, rfl⟩
        | inr p =>
          simp only [Finset.mem_univ, true_and, hL, reduceCtorEq, false_iff]
          rintro ⟨x, hx⟩
          exact nomatch (Prod.mk.inj hx).2
      rw [hmap, Finset.card_map, Finset.card_univ]
    have hc_dbl := hcard1 (k + 1)
      (fun iw : I × (Unit ⊕ Fin (k + 1)) =>
        match iw.2 with
        | Sum.inl () => AddOp.add (iw.1, (Sum.inl () : Unit ⊕ Fin (k + 1))) (iw.1, (Sum.inl () : Unit ⊕ Fin (k + 1)))
        | Sum.inr p => AddOp.copy (iw.1, (Sum.inr p : Unit ⊕ Fin (k + 1))))
      (by rintro ⟨i, _ | _⟩ <;> simp [AddOp.isAdd])
    have hc_pl := hcard1 k
      (fun iw : I × (Unit ⊕ Fin k) =>
        match iw.2 with
        | Sum.inl () => AddOp.add (iw.1, (Sum.inl () : Unit ⊕ Fin (k + 1))) (iw.1, (Sum.inr (Fin.last k) : Unit ⊕ Fin (k + 1)))
        | Sum.inr p => AddOp.copy (iw.1, (Sum.inr p.castSucc : Unit ⊕ Fin (k + 1))))
      (by rintro ⟨i, _ | _⟩ <;> simp [AddOp.isAdd])
    have hn1 :
        ((Finset.univ : Finset (I × (Unit ⊕ Fin (k + 1)))).filter
          (fun iw : I × (Unit ⊕ Fin (k + 1)) =>
            (match iw.2 with
             | Sum.inl () => AddOp.add (iw.1, (Sum.inl () : Unit ⊕ Fin (k + 1))) (iw.1, (Sum.inl () : Unit ⊕ Fin (k + 1)))
             | Sum.inr p => AddOp.copy (iw.1, (Sum.inr p : Unit ⊕ Fin (k + 1)))).isNeg = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro ⟨i, _ | _⟩ _ <;> exact Bool.false_ne_true
    have hn2 :
        ((Finset.univ : Finset (I × (Unit ⊕ Fin k))).filter
          (fun iw : I × (Unit ⊕ Fin k) =>
            (match iw.2 with
             | Sum.inl () => AddOp.add (iw.1, (Sum.inl () : Unit ⊕ Fin (k + 1))) (iw.1, (Sum.inr (Fin.last k) : Unit ⊕ Fin (k + 1)))
             | Sum.inr p => AddOp.copy (iw.1, (Sum.inr p.castSucc : Unit ⊕ Fin (k + 1)))).isNeg = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro ⟨i, _ | _⟩ _ <;> exact Bool.false_ne_true
    rw [hc_dbl, hc_pl, hn1, hn2]
    refine ⟨?_, ?_⟩
    · ring
    · simp only [Finset.card_empty, Nat.zero_add]

/-- **Counted Zero-Multiplier `[AddCommGroup R]` Shared-`T5` Horner Matrix Circuit Dominates
Unshared Signed-Digit Horner and Schoolbook `2 N^3 - N^2` Total Operations
(`counted_hornerT5_addCircuit_dominates_unshared_and_schoolbook`):**
For every `m B n fuel : ℕ` (`1 ≤ B`) and every integer weight matrix
`W : Matrix (Fin m) (Fin (5 * B)) ℤ` with `∀ i k, (W i k).natAbs < 2 ^ fuel`, there exists an
explicit pure-addition circuit `C : AddCircuit (Fin (5 * B) × Fin n) (Fin m × Fin n)` (`0`
multiplications in `R`) such that:
1. Over every `[AddCommGroup R]` and `X : Matrix (Fin (5 * B)) (Fin n) R`,
   `C.eval (fun kj => X kj.1 kj.2) (i, j) = hornerT5MatMul (compileT5Plan fuel W) X i j`, and over
   every `[CommRing R]`, `C.eval (fun kj => X kj.1 kj.2) (i, j) = (W.map Int.cast * X) i j`.
2. `C.adds = 116 * B * n + m * n * ((B - 1) * (fuel + 1) + 2 * fuel)` (`116` binary `+`/`-` gates
   per 5-row input block) and `C.negs = 121 * B * n`.
3. Whenever `1 ≤ n` and `30 ≤ m * (fuel + 1)`, `C.adds < m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel)`
   (strictly dominating unshared column-wise `(fuel + 1)`-plane signed-digit Horner; and whenever
   `60 ≤ m * (fuel + 1)`, `C.adds + C.negs < m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel)`).
4. On square `(5 * B) × (5 * B)` 8-bit signed integer matrices (`m = 5 * B`, `n = 5 * B`, `fuel = 7`,
   `|W_{i, k}| < 128`), `C.adds < 2 * (5 * B) ^ 3 - (5 * B) ^ 2` for all `16 ≤ B` (`N ≥ 80`) and
   `C.adds + C.negs < 2 * (5 * B) ^ 3 - (5 * B) ^ 2` for all `28 ≤ B` (`N ≥ 140`) — using strictly
   fewer total gates than schoolbook matrix multiplication while executing **zero multiplications**. -/
theorem counted_hornerT5_addCircuit_dominates_unshared_and_schoolbook
    (m B n fuel : ℕ) (hB : 1 ≤ B)
    (W : Matrix (Fin m) (Fin (5 * B)) ℤ)
    (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel) :
    ∃ C : AddCircuit (Fin (5 * B) × Fin n) (Fin m × Fin n),
      (∀ {R : Type} [AddCommGroup R] (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n),
        C.eval (fun kj => X kj.1 kj.2) (i, j) = hornerT5MatMul (compileT5Plan fuel W) X i j) ∧
      (∀ {R : Type} [CommRing R] (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n),
        C.eval (fun kj => X kj.1 kj.2) (i, j) = (W.map (Int.cast : ℤ → R) * X) i j) ∧
      C.adds = 116 * B * n + m * n * ((B - 1) * (fuel + 1) + 2 * fuel) ∧
      C.negs = 121 * B * n ∧
      (1 ≤ n → 30 ≤ m * (fuel + 1) →
        C.adds < m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel)) ∧
      (1 ≤ n → 60 ≤ m * (fuel + 1) →
        C.adds + C.negs < m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel)) ∧
      (m = 5 * B → n = 5 * B → fuel = 7 → 16 ≤ B →
        C.adds < 2 * (5 * B) ^ 3 - (5 * B) ^ 2) ∧
      (m = 5 * B → n = 5 * B → fuel = 7 → 28 ≤ B →
        C.adds + C.negs < 2 * (5 * B) ^ 3 - (5 * B) ^ 2) := by
  let plan := compileT5Plan fuel W
  have hcode_idx : ∀ (i : Fin m) (p : ℕ) (b : Fin B),
      0 ≤ plan.codes i p b + 121 ∧ (plan.codes i p b + 121).toNat < 243 := by
    intro i p b
    dsimp [plan, compileT5Plan]
    obtain ⟨h0, hlt, _, _, _⟩ := t5Code_shifted_digits
      ((nafRecode fuel (W i (blockCol5 b 0))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 1))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 2))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 3))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 4))).getD p .zero)
    exact ⟨h0, hlt⟩
  let codeFin (i : Fin m) (p : ℕ) (b : Fin B) : Fin 243 :=
    ⟨(plan.codes i p b + 121).toNat, (hcode_idx i p b).2⟩
  let prepIn : AddCircuit (Fin (5 * B) × Fin n) ((Fin B × Fin n) × Fin 5) :=
    AddCircuit.copyLayer (fun bjc => (blockCol5 bjc.1.1 bjc.2, bjc.1.2))
  let prepTables := prepIn.comp (t5SingleBlockCircuit.mapOuter (Fin B × Fin n))
  let eB : Fin ((B - 1) + 1) ≃ Fin B := finCongr (by omega)
  let planeSumAdd :
      AddCircuit ((Fin B × Fin n) × Fin 243) ((Fin m × Fin n) × Fin (fuel + 1)) :=
    (AddCircuit.copyAndFinSumCircuit (B - 1)
      (C_out := Empty) (S_out := (Fin m × Fin n) × Fin (fuel + 1))
      Empty.elim
      (fun ijp r => ((eB r, ijp.1.2), codeFin ijp.1.1 ijp.2.val (eB r)))).comp
    (AddCircuit.copyLayer Sum.inr)
  let seedHorner :
      AddCircuit ((Fin m × Fin n) × Fin (fuel + 1))
        ((Fin m × Fin n) × (Unit ⊕ Fin fuel)) :=
    AddCircuit.copyLayer
      (fun ijw =>
        match ijw.2 with
        | .inl () => (ijw.1, Fin.last fuel)
        | .inr p => (ijw.1, p.castSucc))
  let C := ((prepTables.comp planeSumAdd).comp seedHorner).comp
    (hornerStepCircuit (Fin m × Fin n) fuel)
  have hC_adds : C.adds = 116 * B * n + m * n * ((B - 1) * (fuel + 1) + 2 * fuel) := by
    simp only [C, prepTables, prepIn, planeSumAdd, seedHorner,
      AddCircuit.adds_comp, AddCircuit.adds_copyLayer, AddCircuit.adds_mapOuter,
      t5SingleBlockCircuit_counts.1, AddCircuit.adds_copyAndFinSumCircuit,
      (counts_hornerStepCircuit (Fin m × Fin n) fuel).1,
      Fintype.card_prod, Fintype.card_fin]
    ring
  have hC_negs : C.negs = 121 * B * n := by
    simp only [C, prepTables, prepIn, planeSumAdd, seedHorner,
      AddCircuit.negs_comp, AddCircuit.negs_copyLayer, AddCircuit.negs_mapOuter,
      t5SingleBlockCircuit_counts.2, AddCircuit.negs_copyAndFinSumCircuit,
      (counts_hornerStepCircuit (Fin m × Fin n) fuel).2,
      Fintype.card_prod, Fintype.card_fin]
    ring
  have hC_eval : ∀ {R : Type} [AddCommGroup R]
      (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n),
      C.eval (fun kj => X kj.1 kj.2) (i, j) = hornerT5MatMul plan X i j := by
    intro R _ X i j
    let env0 : Fin (5 * B) × Fin n → R := fun kj => X kj.1 kj.2
    have htbl : ∀ (b : Fin B) (j' : Fin n) (idx : Fin 243),
        prepTables.eval env0 ((b, j'), idx) = prepareSharedT5Tables X j' b idx := by
      intro b j' idx
      simp only [prepTables, prepIn, AddCircuit.eval_comp, AddCircuit.eval_mapOuter,
        AddCircuit.eval_copyLayer, prepareSharedT5Tables]
      simpa [env0] using t5SingleBlockCircuit_eval_exact
        (fun c => X (blockCol5 b c) j') idx
    have hps := AddCircuit.eval_copyAndFinSumCircuit (B - 1)
      (C_out := Empty) (S_out := (Fin m × Fin n) × Fin (fuel + 1))
      Empty.elim
      (fun ijp r => ((eB r, ijp.1.2), codeFin ijp.1.1 ijp.2.val (eB r)))
      (prepTables.eval env0)
    let psVal (ij : Fin m × Fin n) (p : ℕ) : R :=
      ∑ b : Fin B, lookupT5 (prepareSharedT5Tables X ij.2 b) (plan.codes ij.1 p b)
    have hplane_eq : ∀ (ij : Fin m × Fin n) (p : Fin (fuel + 1)),
        (prepTables.comp planeSumAdd).eval env0 (ij, p) = psVal ij p.val := by
      intro ij p
      simp only [planeSumAdd, AddCircuit.eval_comp, AddCircuit.eval_copyLayer]
      rw [hps.2 (ij, p)]
      have hterm : ∀ r : Fin ((B - 1) + 1),
          prepTables.eval env0 ((eB r, ij.2), codeFin ij.1 p.val (eB r)) =
          lookupT5 (prepareSharedT5Tables X ij.2 (eB r)) (plan.codes ij.1 p.val (eB r)) := by
        intro r
        rw [htbl]
        obtain ⟨h0, hlt⟩ := hcode_idx ij.1 p.val (eB r)
        unfold lookupT5
        dsimp only
        rw [if_pos h0, dif_pos hlt]
      simp_rw [hterm]
      exact Equiv.sum_comp eB
        (fun b => lookupT5 (prepareSharedT5Tables X ij.2 b) (plan.codes ij.1 p.val b))
    simp only [C, AddCircuit.eval_comp]
    have hseed :
        seedHorner.eval (planeSumAdd.eval (prepTables.eval (fun kj => X kj.1 kj.2))) =
        fun ijw : (Fin m × Fin n) × (Unit ⊕ Fin fuel) =>
          match ijw.2 with
          | .inl () => psVal ijw.1 fuel
          | .inr p => psVal ijw.1 p.val := by
      have hcomp_eq :
          planeSumAdd.eval (prepTables.eval (fun kj => X kj.1 kj.2)) =
          (prepTables.comp planeSumAdd).eval env0 := by
        simp [AddCircuit.eval_comp, env0]
      rw [hcomp_eq]
      funext ⟨ij, w⟩
      cases w with
      | inl u =>
        cases u
        simpa [seedHorner] using hplane_eq ij (Fin.last fuel)
      | inr p =>
        simpa [seedHorner] using hplane_eq ij p.castSucc
    rw [hseed, eval_hornerStepCircuit (Fin m × Fin n) fuel
      (fun ij => psVal ij fuel) psVal (i, j)]
    simp only [hornerT5MatMul, Matrix.of_apply]
    have hnum : plan.numPlanes = fuel + 1 := rfl
    rw [hnum, hornerFoldTopDown, add_zero, zero_add]
  refine ⟨C, hC_eval, ?_, hC_adds, hC_negs, ?_, ?_, ?_, ?_⟩
  · intro R _ X i j
    rw [hC_eval X i j]
    exact hornerT5MatMul_exact fuel W hW X i j
  · intro hn h30
    rw [hC_adds]
    have h5B : 1 ≤ 5 * B := by omega
    have hdiff :
        m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel) =
        m * n * ((B - 1) * (fuel + 1) + 2 * fuel) + 4 * B * n * (m * (fuel + 1)) := by
      have hsub1 : 5 * B - 1 = (B - 1) + 4 * B := by omega
      rw [hsub1]
      ring
    rw [hdiff]
    have hlt_bn : 116 * B * n < 4 * B * n * (m * (fuel + 1)) := by
      have hbn_pos : 0 < B * n := Nat.mul_pos (by omega) (by omega)
      have h120 : 116 < 4 * (m * (fuel + 1)) := by omega
      calc 116 * B * n = (B * n) * 116 := by ring
        _ < (B * n) * (4 * (m * (fuel + 1))) := Nat.mul_lt_mul_of_pos_left h120 hbn_pos
        _ = 4 * B * n * (m * (fuel + 1)) := by ring
    omega
  · intro hn h60
    rw [hC_adds, hC_negs]
    have hdiff :
        m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel) =
        m * n * ((B - 1) * (fuel + 1) + 2 * fuel) + 4 * B * n * (m * (fuel + 1)) := by
      have hsub1 : 5 * B - 1 = (B - 1) + 4 * B := by omega
      rw [hsub1]
      ring
    rw [hdiff]
    have hlt_bn : 237 * B * n < 4 * B * n * (m * (fuel + 1)) := by
      have hbn_pos : 0 < B * n := Nat.mul_pos (by omega) (by omega)
      have h240 : 237 < 4 * (m * (fuel + 1)) := by omega
      calc 237 * B * n = (B * n) * 237 := by ring
        _ < (B * n) * (4 * (m * (fuel + 1))) := Nat.mul_lt_mul_of_pos_left h240 hbn_pos
        _ = 4 * B * n * (m * (fuel + 1)) := by ring
    have h237 : 116 * B * n + 121 * B * n = 237 * B * n := by ring
    omega
  · intro hm hn hf h16
    rw [hC_adds, hm, hn, hf]
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' h16
    have hlhs :
        116 * (k + 16) * (5 * (k + 16)) +
          5 * (k + 16) * (5 * (k + 16)) * ((k + 16 - 1) * (7 + 1) + 2 * 7) =
        200 * k ^ 3 + 10330 * k ^ 2 + 176960 * k + 1006080 := by
      have hsub : k + 16 - 1 = k + 15 := by omega
      rw [hsub]
      ring
    have hrhs :
        2 * (5 * (k + 16)) ^ 3 - (5 * (k + 16)) ^ 2 =
        (200 * k ^ 3 + 10330 * k ^ 2 + 176960 * k + 1006080) +
        (50 * k ^ 3 + 1645 * k ^ 2 + 14240 * k + 11520) := by
      have hgap :
          2 * (5 * (k + 16)) ^ 3 =
          (5 * (k + 16)) ^ 2 +
          (200 * k ^ 3 + 10330 * k ^ 2 + 176960 * k + 1006080) +
          (50 * k ^ 3 + 1645 * k ^ 2 + 14240 * k + 11520) := by
        ring
      omega
    rw [hlhs, hrhs]
    omega
  · intro hm hn hf h28
    rw [hC_adds, hC_negs, hm, hn, hf]
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' h28
    have hlhs :
        (116 * (k + 28) * (5 * (k + 28)) +
          5 * (k + 28) * (5 * (k + 28)) * ((k + 28 - 1) * (7 + 1) + 2 * 7)) +
          121 * (k + 28) * (5 * (k + 28)) =
        200 * k ^ 3 + 18135 * k ^ 2 + 545160 * k + 5437040 := by
      have hsub : k + 28 - 1 = k + 27 := by omega
      rw [hsub]
      ring
    have hrhs :
        2 * (5 * (k + 28)) ^ 3 - (5 * (k + 28)) ^ 2 =
        (200 * k ^ 3 + 18135 * k ^ 2 + 545160 * k + 5437040) +
        (50 * k ^ 3 + 2840 * k ^ 2 + 41440 * k + 31360) := by
      have hgap :
          2 * (5 * (k + 28)) ^ 3 =
          (5 * (k + 28)) ^ 2 +
          (200 * k ^ 3 + 18135 * k ^ 2 + 545160 * k + 5437040) +
          (50 * k ^ 3 + 2840 * k ^ 2 + 41440 * k + 31360) := by
        ring
      omega
    rw [hlhs, hrhs]
    omega

end PaperProofs.SharedTernaryHorner

end
