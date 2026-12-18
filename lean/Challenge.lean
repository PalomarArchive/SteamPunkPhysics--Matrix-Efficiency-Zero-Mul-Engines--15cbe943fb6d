module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.BigOperators.Pi
public import Mathlib.Algebra.MvPolynomial.Basic
public import Mathlib.Algebra.MvPolynomial.Equiv
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Data.Finset.Max
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Units
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.LinearAlgebra.Basis.VectorSpace
public import Mathlib.LinearAlgebra.Matrix.Permanent
public import Mathlib.Tactic
/-! # Challenge Statements: Exact Hyperplane-Incidence Kernels and Zero-Multiplier Matrix Engines
Twelve principal formal statements across `CartesianGridBoundary`, `HyperplaneIncidence`,
`Sub225Complexity`, and `SharedTernaryHorner`. -/
@[expose] public section
namespace PaperProofs.CartesianGridBoundary
open scoped BigOperators Polynomial
theorem finite_branch_rational_cartesian_grid_forces_poly {R : Type*} [CommRing R] [IsDomain R]
    {m B : ℕ} (S : Fin m → Set R) (hS : ∀ i : Fin m, (S i).Infinite)
    (p q : Fin B → MvPolynomial (Fin m) R) (Q : MvPolynomial (Fin m) R)
    (hcover : ∀ x : Fin m → R, (∀ i : Fin m, x i ∈ S i) →
      ∃ b : Fin B,
        MvPolynomial.eval x (q b) ≠ 0 ∧
        MvPolynomial.eval x (p b) = MvPolynomial.eval x (q b) * MvPolynomial.eval x Q) :
    ∃ b : Fin B, q b ≠ 0 ∧ p b = q b * Q := by sorry
end PaperProofs.CartesianGridBoundary
namespace PaperProofs.HyperplaneIncidence
open scoped BigOperators
instance factPrime5 : Fact (Nat.Prime 5) := ⟨by decide⟩
abbrev Vec5 (d : ℕ) := Fin d → ZMod 5
def q5 (d : ℕ) : ℕ := 5 ^ (d - 1)
def mu5 (d : ℕ) : ℕ := (5 ^ (d - 1) - 1) / 4
def IsCanonicalDir {d : ℕ} (p : Vec5 d) : Prop :=
  ∃ m : Fin d, p m = 1 ∧ ∀ j : Fin d, m < j → p j = 0
instance {d : ℕ} (p : Vec5 d) : Decidable (IsCanonicalDir p) := by
  unfold IsCanonicalDir
  infer_instance
def isCanonicalDir {d : ℕ} (p : Vec5 d) : Bool :=
  decide (IsCanonicalDir p)
def canonDirs (d : ℕ) : Finset (Vec5 d) :=
  Finset.univ.filter (fun p => isCanonicalDir p = true)
def dot5 {d : ℕ} (p x : Vec5 d) : ZMod 5 :=
  ∑ i : Fin d, p i * x i
def totalSum {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) : R :=
  ∑ x : Vec5 d, f x
def sliceSum {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) (p : Vec5 d) (t : ZMod 5) : R :=
  ∑ x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 p x = t), f x
def pooled {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) (y : Vec5 d) : R :=
  ∑ p ∈ canonDirs d, sliceSum f p (dot5 p y)
theorem incidence_inversion_exact {R : Type*} [CommRing R] {d : ℕ} (hd : 1 ≤ d)
    (f : Vec5 d → R) (y : Vec5 d) :
    pooled f y - (mu5 d : R) * totalSum f = ((5 ^ (d - 1) : ℕ) : R) * f y := by sorry
theorem four_term_hybrid_matmul_exact {R I K : Type*} [CommRing R]
    [Fintype I] [DecidableEq I] [Fintype K] [DecidableEq K]
    {m n : ℕ}
    (A : Matrix (Fin m) I R) (B : Matrix I (Fin n) R)
    (u : Fin m → R) (v : I → R)
    (C : Matrix (Fin m) K R) (R_mat : Matrix K I R) (E : Matrix (Fin m) I R)
    (hA : A = Matrix.of (fun i k => u i + v k) + C * R_mat + E)
    (i : Fin m) (j : Fin n) :
    (A * B) i j =
      u i * (∑ k : I, B k j) +
      (∑ k : I, v k * B k j) +
      (C * (R_mat * B)) i j +
      (E * B) i j := by sorry
theorem det_total_plus_contrast_factorization_exact {R : Type*} [CommRing R] {N L : ℕ}
    (A : Matrix (Fin N) (Fin N) R)
    (π_r π_c : Equiv.Perm (Fin N))
    (v : Fin N → R)
    (e : Fin N ≃ Fin 1 ⊕ (Fin 4 × Fin L))
    (h00 : R)
    (L_orig : Matrix (Fin 4 × Fin L) (Fin 1) R)
    (D : Fin L → Matrix (Fin 4) (Fin 4) R)
    (R_chart : Matrix (Fin 1 ⊕ (Fin 4 × Fin L)) (Fin 1 ⊕ (Fin 4 × Fin L)) R)
    (hA : A = Matrix.of fun i j =>
      v j * (Matrix.fromBlocks (Matrix.of ![![h00]]) 0 L_orig (Matrix.blockDiagonal D) * R_chart)
        (e (π_r i)) (e (π_c j))) :
    A.det =
      ((Equiv.Perm.sign π_r : ℤ) : R) * ((Equiv.Perm.sign π_c : ℤ) : R) *
        (∏ j : Fin N, v j) * h00 * (∏ p : Fin L, (D p).det) * R_chart.det := by sorry
end PaperProofs.HyperplaneIncidence
namespace PaperProofs.Sub225Complexity
open scoped BigOperators
def orderN (d : ℕ) : ℕ := 5 ^ d
def hybridMuls (d k e : ℕ) : ℕ := (2 + k + e) * (orderN d) ^ 2
def prunedRadixAddsPerVec : ℕ → ℕ
  | 0 => 0
  | 1 => 4
  | m + 2 => 20 * m * 5 ^ (m + 2) + 104
def hybridTotalOps (d k e : ℕ) : ℕ :=
  20 * d * (orderN d) ^ 2 + (5 + 2 * k + 2 * e) * (orderN d) ^ 2
def hybridPrunedTotalOps (d k e : ℕ) : ℕ :=
  prunedRadixAddsPerVec d * orderN d + (5 + 2 * k + 2 * e) * (orderN d) ^ 2
theorem sub225_half_gate_bound_d6_4tap :
    (2 * (4 * (orderN 6) ^ 2)) ^ 4 < (orderN 6) ^ 9 ∧
    (2 * hybridMuls 6 1 1) ^ 4 < (orderN 6) ^ 9 := by sorry
theorem hybrid_total_ops_eventually_below_half_n225 (k e : ℕ) :
    ∃ d₀ : ℕ, ∀ d ≥ d₀,
      (2 * hybridTotalOps d k e) ^ 4 < (orderN d) ^ 9 ∧
      (2 * hybridPrunedTotalOps d k e) ^ 4 < (orderN d) ^ 9 := by sorry
theorem woodbury_port_background_solve_exact {R : Type*} [CommRing R] {N r : ℕ}
    (E : Matrix (Fin N) (Fin N) R)
    (U V R_resp : Matrix (Fin N) (Fin r) R)
    (b z : Fin N → R) (w : Fin r → R)
    (hz : E.mulVec z = b)
    (hR : E * R_resp = U)
    (hw : (1 + V.transpose * R_resp).mulVec w = V.transpose.mulVec z) :
    (E + U * V.transpose).mulVec (z - R_resp.mulVec w) = b := by sorry
def refreshedFactorTotalMuls (N sumCombinedRanks : ℕ) : ℕ :=
  N ^ 3 + 3 * N ^ 2 * sumCombinedRanks
theorem refreshed_factor_quarter_power_rank_below_half_n225
    (N Q sumCombinedRanks : ℕ)
    (hN : 1 ≤ N)
    (hQ : 9 ^ 4 * N ^ 3 ≤ Q ^ 4)
    (hRank : (8 * sumCombinedRanks) ^ 4 ≤ Q ^ 4 * N) :
    (2 * refreshedFactorTotalMuls N sumCombinedRanks) ^ 4 < Q ^ 4 * N ^ 9 := by sorry
def projectivePrefixIntermediate : ℕ → ℕ
  | 0 => 0
  | s + 1 => 5 * projectivePrefixIntermediate s + 4 + 25 * (5 ^ s - 1)
def projectivePrefixForward (s : ℕ) : ℕ :=
  5 * projectivePrefixIntermediate s + 4 + 20 * (5 ^ s - 1)
theorem projectivePrefix_forward_formula (s : ℕ) :
    4 * projectivePrefixForward s + 25 * 5 ^ (s + 1) = 20 * (s + 1) * 5 ^ (s + 1) + 41 := by sorry
end PaperProofs.Sub225Complexity
namespace PaperProofs.SharedTernaryHorner
open scoped BigOperators
instance instNeZeroFive : NeZero (5 : ℕ) := ⟨Nat.succ_ne_zero 4⟩
inductive Trit where
  | neg1
  | zero
  | pos1
deriving DecidableEq, Fintype, Repr
namespace Trit
def toInt : Trit → ℤ
  | neg1 => -1
  | zero => 0
  | pos1 => 1
def applyAdd {R : Type*} [AddCommGroup R] : Trit → R → R
  | neg1, x => -x
  | zero, _ => 0
  | pos1, x => x
end Trit
def nafStep (n : ℤ) : Trit × ℤ :=
  if n % 2 = 0 then (.zero, n / 2)
  else if n % 4 = 1 then (.pos1, (n - 1) / 2)
  else (.neg1, (n + 1) / 2)
def nafRecodeAux : ℕ → ℤ → List Trit
  | 0, _ => []
  | k + 1, n =>
    let step := nafStep n
    step.1 :: nafRecodeAux k step.2
def nafRecode (fuel : ℕ) (n : ℤ) : List Trit :=
  nafRecodeAux (fuel + 1) n
def nafEval : List Trit → ℤ
  | [] => 0
  | t :: ts =>
    let hi := nafEval ts
    t.applyAdd 1 + (hi + hi)
def IsNonAdjacent : List Trit → Prop
  | [] => True
  | [_] => True
  | t₁ :: t₂ :: rest => (t₁ = .zero ∨ t₂ = .zero) ∧ IsNonAdjacent (t₂ :: rest)
theorem nafRecode_unique (fuel : ℕ) (n : ℤ) (ts : List Trit)
    (hlen : ts.length = fuel + 1) (hna : IsNonAdjacent ts) (heval : nafEval ts = n) :
    ts = nafRecode fuel n := by sorry
def t4Code (t0 t1 t2 t3 : Trit) : ℤ :=
  t0.toInt + 3 * t1.toInt + 9 * t2.toInt + 27 * t3.toInt
def pair01 {R : Type*} [AddCommGroup R] (u0 u1 : R) : Fin 9 → R
  | ⟨0, _⟩ => -(u0 + u1) | ⟨1, _⟩ => -u1 | ⟨2, _⟩ => u0 - u1
  | ⟨3, _⟩ => -u0 | ⟨4, _⟩ => 0 | ⟨5, _⟩ => u0
  | ⟨6, _⟩ => -(u0 - u1) | ⟨7, _⟩ => u1 | ⟨8, _⟩ => u0 + u1
def buildT4Table {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 : R) : Fin 41 → R :=
  fun c =>
    pair01 v0 v1 ⟨(c.val + 40) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
    pair01 v2 v3 ⟨(c.val + 40) / 9, Nat.div_lt_of_lt_mul (Nat.add_lt_add_right c.isLt 40)⟩
def lookupT4 {R : Type*} [AddCommGroup R] (tbl : Fin 41 → R) (code : ℤ) : R :=
  if 0 ≤ code then
    if h : code.toNat < 41 then tbl ⟨code.toNat, h⟩ else 0
  else
    if h : (-code).toNat < 41 then -tbl ⟨(-code).toNat, h⟩ else 0
def blockCol {B : ℕ} (b : Fin B) (c : Fin 4) : Fin (4 * B) :=
  ⟨4 * b.val + c.val,
    Nat.lt_of_lt_of_le (Nat.mul_succ 4 b.val ▸ Nat.add_lt_add_left c.isLt (4 * b.val))
      (Nat.mul_le_mul_left 4 b.isLt)⟩
structure CompiledT4Plan (m B : ℕ) where
  numPlanes : ℕ
  codes : Fin m → ℕ → Fin B → ℤ
def compileT4Plan {m B : ℕ} (fuel : ℕ) (W : Matrix (Fin m) (Fin (4 * B)) ℤ) : CompiledT4Plan m B where
  numPlanes := fuel + 1
  codes := fun i p b =>
    t4Code
      ((nafRecode fuel (W i (blockCol b 0))).getD p .zero)
      ((nafRecode fuel (W i (blockCol b 1))).getD p .zero)
      ((nafRecode fuel (W i (blockCol b 2))).getD p .zero)
      ((nafRecode fuel (W i (blockCol b 3))).getD p .zero)
def prepareSharedT4Tables {R : Type*} [AddCommGroup R] {B n : ℕ}
    (X : Matrix (Fin (4 * B)) (Fin n) R) (j : Fin n) (b : Fin B) : Fin 41 → R :=
  buildT4Table (X (blockCol b 0) j) (X (blockCol b 1) j) (X (blockCol b 2) j) (X (blockCol b 3) j)
def hornerFoldTopDown {R : Type*} [AddCommGroup R] (planeSum : ℕ → R) : ℕ → R → R
  | 0, acc => acc
  | k + 1, acc => hornerFoldTopDown planeSum k ((acc + acc) + planeSum k)
def hornerT4MatMul {R : Type*} [AddCommGroup R] {m B n : ℕ}
    (plan : CompiledT4Plan m B) (X : Matrix (Fin (4 * B)) (Fin n) R) : Matrix (Fin m) (Fin n) R :=
  let sharedTables := prepareSharedT4Tables X
  Matrix.of fun i j =>
    hornerFoldTopDown (fun p => ∑ b : Fin B, lookupT4 (sharedTables j b) (plan.codes i p b)) plan.numPlanes 0
theorem hornerT4MatMul_exact {R : Type*} [CommRing R] {m B n : ℕ}
    (fuel : ℕ) (W : Matrix (Fin m) (Fin (4 * B)) ℤ) (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel)
    (X : Matrix (Fin (4 * B)) (Fin n) R) (i : Fin m) (j : Fin n) :
    hornerT4MatMul (compileT4Plan fuel W) X i j = (W.map (Int.cast : ℤ → R) * X) i j := by sorry
def t5Code (t0 t1 t2 t3 t4 : Trit) : ℤ :=
  t0.toInt + 3 * t1.toInt + 9 * t2.toInt + 27 * t3.toInt + 81 * t4.toInt
def singleTritTable {R : Type*} [AddCommGroup R] (u : R) : Fin 3 → R
  | ⟨0, _⟩ => -u | ⟨1, _⟩ => 0 | ⟨2, _⟩ => u
def buildT5Table {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 v4 : R) : Fin 243 → R :=
  fun c =>
    pair01 v0 v1 ⟨c.val % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
    pair01 v2 v3 ⟨(c.val / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
    singleTritTable v4 ⟨c.val / 81, Nat.div_lt_of_lt_mul c.isLt⟩
def lookupT5 {R : Type*} [AddCommGroup R] (tbl : Fin 243 → R) (code : ℤ) : R :=
  let shifted : ℤ := code + 121
  if 0 ≤ shifted then
    if h : shifted.toNat < 243 then tbl ⟨shifted.toNat, h⟩ else 0
  else 0
def blockCol5 {B : ℕ} (b : Fin B) (c : Fin 5) : Fin (5 * B) :=
  ⟨5 * b.val + c.val,
    Nat.lt_of_lt_of_le (Nat.mul_succ 5 b.val ▸ Nat.add_lt_add_left c.isLt (5 * b.val))
      (Nat.mul_le_mul_left 5 b.isLt)⟩
structure CompiledT5Plan (m B : ℕ) where
  numPlanes : ℕ
  codes : Fin m → ℕ → Fin B → ℤ
def compileT5Plan {m B : ℕ} (fuel : ℕ) (W : Matrix (Fin m) (Fin (5 * B)) ℤ) : CompiledT5Plan m B where
  numPlanes := fuel + 1
  codes := fun i p b =>
    t5Code
      ((nafRecode fuel (W i (blockCol5 b 0))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 1))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 2))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 3))).getD p .zero)
      ((nafRecode fuel (W i (blockCol5 b 4))).getD p .zero)
def prepareSharedT5Tables {R : Type*} [AddCommGroup R] {B n : ℕ}
    (X : Matrix (Fin (5 * B)) (Fin n) R) (j : Fin n) (b : Fin B) : Fin 243 → R :=
  buildT5Table (X (blockCol5 b 0) j) (X (blockCol5 b 1) j) (X (blockCol5 b 2) j)
    (X (blockCol5 b 3) j) (X (blockCol5 b 4) j)
def hornerT5MatMul {R : Type*} [AddCommGroup R] {m B n : ℕ}
    (plan : CompiledT5Plan m B) (X : Matrix (Fin (5 * B)) (Fin n) R) : Matrix (Fin m) (Fin n) R :=
  let sharedTables := prepareSharedT5Tables X
  Matrix.of fun i j =>
    hornerFoldTopDown (fun p => ∑ b : Fin B, lookupT5 (sharedTables j b) (plan.codes i p b)) plan.numPlanes 0
theorem hornerT5MatMul_exact {R : Type*} [CommRing R] {m B n : ℕ}
    (fuel : ℕ) (W : Matrix (Fin m) (Fin (5 * B)) ℤ) (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel)
    (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n) :
    hornerT5MatMul (compileT5Plan fuel W) X i j = (W.map (Int.cast : ℤ → R) * X) i j := by sorry
end PaperProofs.SharedTernaryHorner
end
