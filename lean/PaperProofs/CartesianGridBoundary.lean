module

/-
Formal verification of the Model 1 vs. Models 2–3 formal circuit boundary:
Combinatorial Nullstellensatz and rational-branch forcing on infinite Cartesian grids
(`PaperProofs.CartesianGridBoundary`, 7 public theorems, 100% original MIT code over Mathlib4).

Proves over any integral domain `R` that if finitely many polynomial or rational branches
`(p_b, q_b)` (`b : Fin B`) cover a target multivariate polynomial `Q` (such as an entry of
`A * B` or `per(X)`) across an infinite Cartesian product grid `∏ i, S i`, at least one
branch satisfies `q_b ≠ 0` and `p_b = q_b * Q` identically as formal `MvPolynomial`s.
-/
public import Mathlib.Algebra.BigOperators.Pi
public import Mathlib.Algebra.MvPolynomial.Basic
public import Mathlib.Algebra.MvPolynomial.Equiv
public import Mathlib.Algebra.Polynomial.BigOperators
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.LinearAlgebra.Matrix.Permanent
public import Mathlib.Tactic

@[expose] public section

namespace PaperProofs.CartesianGridBoundary

open scoped BigOperators Polynomial

section CartesianGridForcing

/-- Any multivariate polynomial over `Fin 0` equals its constant evaluation at `Fin.elim0`. -/
private theorem mvPoly_fin0_eq_C_eval {R : Type*} [CommSemiring R]
    (F : MvPolynomial (Fin 0) R) :
    F = MvPolynomial.C (MvPolynomial.eval Fin.elim0 F) := by
  induction F using MvPolynomial.induction_on with
  | C a => simp
  | add p q ihp ihq => rw [map_add, map_add, ← ihp, ← ihq]
  | mul_X _ i => exact Fin.elim0 i

/-- **Combinatorial Nullstellensatz on Infinite Cartesian Grids
(`mvPoly_eq_zero_of_eval_zero_on_infinite_grid`):**
Over any integral domain `R` (`[CommRing R] [IsDomain R]`), if `S : Fin m → Set R` has infinite
components `(S i).Infinite` for every `i : Fin m`, and `F : MvPolynomial (Fin m) R` vanishes at
every point of the Cartesian product `∏ i, S i`, then `F = 0` formally. -/
theorem mvPoly_eq_zero_of_eval_zero_on_infinite_grid {R : Type*} [CommRing R] [IsDomain R]
    {m : ℕ} (S : Fin m → Set R) (hS : ∀ i : Fin m, (S i).Infinite)
    (F : MvPolynomial (Fin m) R)
    (hzero : ∀ x : Fin m → R, (∀ i : Fin m, x i ∈ S i) → MvPolynomial.eval x F = 0) :
    F = 0 := by
  classical
  induction m with
  | zero =>
    rw [mvPoly_fin0_eq_C_eval F, hzero Fin.elim0 (fun i => Fin.elim0 i), map_zero]
  | succ m ih =>
    let p : Polynomial (MvPolynomial (Fin m) R) := MvPolynomial.finSuccEquiv R m F
    have hp0 : p = 0 := by
      apply Polynomial.ext
      intro d
      simp only [Polynomial.coeff_zero]
      apply ih (fun i : Fin m => S i.succ) (fun i => hS i.succ) (p.coeff d)
      intro x_rest hx_rest
      let q : Polynomial R := p.map (MvPolynomial.eval x_rest)
      have hqd : q.coeff d = MvPolynomial.eval x_rest (p.coeff d) := by
        simp [q, Polynomial.coeff_map]
      rw [← hqd]
      have hq0 : q = 0 := by
        by_contra hq_ne
        have hsub : S 0 ⊆ (q.roots.toFinset : Set R) := by
          intro y hy
          rw [Finset.mem_coe, Multiset.mem_toFinset, Polynomial.mem_roots hq_ne,
            Polynomial.IsRoot.def]
          have hall : ∀ j : Fin (m + 1), (Fin.cons y x_rest : Fin (m + 1) → R) j ∈ S j := by
            intro j
            refine Fin.cases ?_ ?_ j
            · simpa using hy
            · intro i
              simpa using hx_rest i
          have hev := hzero (Fin.cons y x_rest : Fin (m + 1) → R) hall
          rw [MvPolynomial.eval_eq_eval_mv_eval' x_rest y F] at hev
          simpa [p, q] using hev
        exact hS 0 ((q.roots.toFinset).finite_toSet.subset hsub)
      simp [hq0]
    apply (MvPolynomial.finSuccEquiv R m).injective
    simpa [p] using hp0

/-- **Infinite Cartesian-Grid Multivariate Polynomial Identity
(`mvPoly_eq_of_infinite_cartesian_grid`):**
Over any integral domain `R`, two formal polynomials `P, Q : MvPolynomial (Fin m) R` agreeing on
an infinite Cartesian grid `∏ i, S i` are identical (`P = Q`). -/
theorem mvPoly_eq_of_infinite_cartesian_grid {R : Type*} [CommRing R] [IsDomain R]
    {m : ℕ} (S : Fin m → Set R) (hS : ∀ i : Fin m, (S i).Infinite)
    (P Q : MvPolynomial (Fin m) R)
    (heq : ∀ x : Fin m → R, (∀ i : Fin m, x i ∈ S i) →
      MvPolynomial.eval x P = MvPolynomial.eval x Q) :
    P = Q := by
  have h0 : P - Q = 0 := by
    apply mvPoly_eq_zero_of_eval_zero_on_infinite_grid S hS (P - Q)
    intro x hx
    rw [map_sub, heq x hx, sub_self]
  exact sub_eq_zero.mp h0

/-- **Finite-Branch Selector Forcing on Infinite Cartesian Grids
(`finite_branch_cartesian_grid_forces_poly`):**
Over any integral domain `R`, if `S : Fin m → Set R` has infinite components `(S i).Infinite` and
a finite family of `B` polynomials `P : Fin B → MvPolynomial (Fin m) R` pointwise covers `Q` across
the Cartesian grid `∏ i, S i`, then at least one branch `b : Fin B` satisfies `P b = Q` as a formal
multivariate polynomial. -/
theorem finite_branch_cartesian_grid_forces_poly {R : Type*} [CommRing R] [IsDomain R]
    {m B : ℕ} (S : Fin m → Set R) (hS : ∀ i : Fin m, (S i).Infinite)
    (P : Fin B → MvPolynomial (Fin m) R) (Q : MvPolynomial (Fin m) R)
    (hcover : ∀ x : Fin m → R, (∀ i : Fin m, x i ∈ S i) →
      ∃ b : Fin B, MvPolynomial.eval x (P b) = MvPolynomial.eval x Q) :
    ∃ b : Fin B, P b = Q := by
  let F : MvPolynomial (Fin m) R := ∏ b : Fin B, (P b - Q)
  have hF0 : F = 0 := by
    apply mvPoly_eq_zero_of_eval_zero_on_infinite_grid S hS F
    intro x hx
    obtain ⟨b, hb⟩ := hcover x hx
    dsimp [F]
    rw [map_prod]
    apply Finset.prod_eq_zero (Finset.mem_univ b)
    rw [map_sub, hb, sub_self]
  dsimp [F] at hF0
  obtain ⟨b, _, hb0⟩ := Finset.prod_eq_zero_iff.mp hF0
  exact ⟨b, sub_eq_zero.mp hb0⟩

/-- Generic `n × n` indeterminate matrix over `MvPolynomial (Fin (n * n)) R` indexed via
`finProdFinEquiv : Fin n × Fin n ≃ Fin (n * n)`. -/
noncomputable def indetMatrix (n : ℕ) (R : Type*) [CommSemiring R] :
    Matrix (Fin n) (Fin n) (MvPolynomial (Fin (n * n)) R) :=
  Matrix.of fun i j => MvPolynomial.X (finProdFinEquiv (i, j))

/-- Evaluating the formal permanent of `indetMatrix n R` at `x : Fin (n * n) → R` produces the
matrix permanent `(Matrix.of fun i j => x (finProdFinEquiv (i, j))).permanent`. -/
theorem eval_permanent_indetMatrix {R : Type*} [CommSemiring R] (n : ℕ)
    (x : Fin (n * n) → R) :
    MvPolynomial.eval x (indetMatrix n R).permanent =
      (Matrix.of fun i j : Fin n => x (finProdFinEquiv (i, j))).permanent := by
  unfold Matrix.permanent indetMatrix
  simp [map_sum, map_prod]

/-- **Infinite Cartesian-Grid Formal Permanent Forcing
(`finite_branch_cartesian_grid_forces_permanent`):**
Over any integral domain `R` (for example `ℤ` or `ℚ` on a product of `n^2` disjoint infinite prime
sets), any finite family of `B` polynomial circuits `P : Fin B → MvPolynomial (Fin (n * n)) R`
evaluating to the `n × n` permanent at every point of `∏ k, S k` contains a branch `b : Fin B`
formally identical to `(indetMatrix n R).permanent`. -/
theorem finite_branch_cartesian_grid_forces_permanent {R : Type*} [CommRing R] [IsDomain R]
    {n B : ℕ} (S : Fin (n * n) → Set R) (hS : ∀ k : Fin (n * n), (S k).Infinite)
    (P : Fin B → MvPolynomial (Fin (n * n)) R)
    (hcover : ∀ x : Fin (n * n) → R, (∀ k : Fin (n * n), x k ∈ S k) →
      ∃ b : Fin B,
        MvPolynomial.eval x (P b) =
          (Matrix.of fun i j : Fin n => x (finProdFinEquiv (i, j))).permanent) :
    ∃ b : Fin B, P b = (indetMatrix n R).permanent := by
  apply finite_branch_cartesian_grid_forces_poly S hS P (indetMatrix n R).permanent
  intro x hx
  obtain ⟨b, hb⟩ := hcover x hx
  refine ⟨b, ?_⟩
  rw [eval_permanent_indetMatrix, hb]

/-- **Rational-Branch Infinite Cartesian-Grid Forcing (`finite_branch_rational_cartesian_grid_forces_poly`):**
Over any integral domain `R`, if `S : Fin m → Set R` has infinite components `(S i).Infinite` and
finitely many rational branches `(p_b, q_b)` (`b : Fin B`) cover `Q` across `∏ i, S i` with
nonvanishing denominator (`eval x (q b) ≠ 0` and `eval x (p b) = eval x (q b) * eval x Q`),
then there exists a branch `b : Fin B` with `q b ≠ 0` and `p b = q b * Q` formally in
`MvPolynomial (Fin m) R`. -/
theorem finite_branch_rational_cartesian_grid_forces_poly {R : Type*} [CommRing R] [IsDomain R]
    {m B : ℕ} (S : Fin m → Set R) (hS : ∀ i : Fin m, (S i).Infinite)
    (p q : Fin B → MvPolynomial (Fin m) R) (Q : MvPolynomial (Fin m) R)
    (hcover : ∀ x : Fin m → R, (∀ i : Fin m, x i ∈ S i) →
      ∃ b : Fin B,
        MvPolynomial.eval x (q b) ≠ 0 ∧
        MvPolynomial.eval x (p b) = MvPolynomial.eval x (q b) * MvPolynomial.eval x Q) :
    ∃ b : Fin B, q b ≠ 0 ∧ p b = q b * Q := by
  classical
  let active : Finset (Fin B) := (Finset.univ : Finset (Fin B)).filter (fun b => q b ≠ 0)
  let F : MvPolynomial (Fin m) R := ∏ b ∈ active, (p b - q b * Q)
  have hF0 : F = 0 := by
    apply mvPoly_eq_zero_of_eval_zero_on_infinite_grid S hS F
    intro x hx
    obtain ⟨b, hqb_ne, hpeq⟩ := hcover x hx
    have hb_act : b ∈ active := by
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ b, ?_⟩
      intro hq0
      rw [hq0, map_zero] at hqb_ne
      exact hqb_ne rfl
    dsimp [F]
    rw [map_prod]
    apply Finset.prod_eq_zero hb_act
    rw [map_sub, map_mul, hpeq, sub_self]
  dsimp [F] at hF0
  obtain ⟨b, hb_act, hb0⟩ := Finset.prod_eq_zero_iff.mp hF0
  exact ⟨b, (Finset.mem_filter.mp hb_act).2, sub_eq_zero.mp hb0⟩

/-- **Rational-Branch Infinite Cartesian-Grid Formal Permanent Forcing
(`finite_branch_rational_cartesian_grid_forces_permanent`):**
Over any integral domain `R`, if `S : Fin (n * n) → Set R` has infinite components `(S k).Infinite`
and finitely many rational polynomial pairs `(p_b, q_b)` (`b : Fin B`) cover the `n × n` permanent
at every matrix on `∏ k, S k` (`eval x (q b) ≠ 0` and `eval x (p b) = eval x (q b) * per(X)`),
then there exists `b : Fin B` such that `q b ≠ 0` and `p b = q b * (indetMatrix n R).permanent`
identically as formal `MvPolynomial`s. -/
theorem finite_branch_rational_cartesian_grid_forces_permanent {R : Type*} [CommRing R] [IsDomain R]
    {n B : ℕ} (S : Fin (n * n) → Set R) (hS : ∀ k : Fin (n * n), (S k).Infinite)
    (p q : Fin B → MvPolynomial (Fin (n * n)) R)
    (hcover : ∀ x : Fin (n * n) → R, (∀ k : Fin (n * n), x k ∈ S k) →
      ∃ b : Fin B,
        MvPolynomial.eval x (q b) ≠ 0 ∧
        MvPolynomial.eval x (p b) =
          MvPolynomial.eval x (q b) *
            (Matrix.of fun i j : Fin n => x (finProdFinEquiv (i, j))).permanent) :
    ∃ b : Fin B, q b ≠ 0 ∧ p b = q b * (indetMatrix n R).permanent := by
  apply finite_branch_rational_cartesian_grid_forces_poly S hS p q (indetMatrix n R).permanent
  intro x hx
  obtain ⟨b, hqb, hpb⟩ := hcover x hx
  refine ⟨b, hqb, ?_⟩
  rw [eval_permanent_indetMatrix, hpb]

end CartesianGridForcing

end PaperProofs.CartesianGridBoundary

end
