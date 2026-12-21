module

/-
Formal verification of the finite projective hyperplane-incidence algebra over `(ZMod 5)^d`
and the exact four-term hybrid affine-incidence matrix multiplication identity.
-/
public import Mathlib.Data.ZMod.Basic
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Fintype.Units
public import Mathlib.Data.Finset.Max
public import Mathlib.LinearAlgebra.Basis.VectorSpace
public import Mathlib.Tactic

@[expose] public section

namespace PaperProofs.HyperplaneIncidence

open scoped BigOperators

instance factPrime5 : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- Ambient finite vector space `(ZMod 5)^d`. -/
abbrev Vec5 (d : ℕ) := Fin d → ZMod 5

/-- Projective fiber scale `q_d = 5^(d - 1)`. -/
def q5 (d : ℕ) : ℕ := 5 ^ (d - 1)

/-- Off-diagonal hyperplane coincidence count `μ_d = (5^(d - 1) - 1) / 4`. -/
def mu5 (d : ℕ) : ℕ := (5 ^ (d - 1) - 1) / 4

/-! ## Part 1: Canonical Projective Representatives in `(ZMod 5)^d` -/

/-- A vector `p : Fin d → ZMod 5` is a canonical projective direction iff it is nonzero and
its highest nonzero coordinate index `m : Fin d` satisfies `p m = 1`. -/
def IsCanonicalDir {d : ℕ} (p : Vec5 d) : Prop :=
  ∃ m : Fin d, p m = 1 ∧ ∀ j : Fin d, m < j → p j = 0

instance {d : ℕ} (p : Vec5 d) : Decidable (IsCanonicalDir p) := by
  unfold IsCanonicalDir
  infer_instance

/-- Boolean predicate for canonical projective representatives. -/
def isCanonicalDir {d : ℕ} (p : Vec5 d) : Bool :=
  decide (IsCanonicalDir p)

/-- The finite set of canonical projective directions in `(ZMod 5)^d`. -/
def canonDirs (d : ℕ) : Finset (Vec5 d) :=
  Finset.univ.filter (fun p => isCanonicalDir p = true)

@[simp] theorem mem_canonDirs {d : ℕ} {p : Vec5 d} :
    p ∈ canonDirs d ↔ IsCanonicalDir p := by
  simp [canonDirs, isCanonicalDir]

theorem canonDir_ne_zero {d : ℕ} {p : Vec5 d} (hp : p ∈ canonDirs d) : p ≠ 0 := by
  rw [mem_canonDirs] at hp
  obtain ⟨m, hm1, _⟩ := hp
  intro h0
  have : p m = 0 := by simp [h0]
  rw [hm1] at this
  exact one_ne_zero this

theorem isCanonicalDir_pivot_unique {d : ℕ} {p : Vec5 d} {m₁ m₂ : Fin d}
    (h₁ : p m₁ = 1 ∧ ∀ j : Fin d, m₁ < j → p j = 0)
    (h₂ : p m₂ = 1 ∧ ∀ j : Fin d, m₂ < j → p j = 0) : m₁ = m₂ := by
  rcases lt_trichotomy m₁ m₂ with hlt | heq | hgt
  · have hz := h₁.2 m₂ hlt
    rw [h₂.1] at hz
    exact False.elim (one_ne_zero hz)
  · exact heq
  · have hz := h₂.2 m₁ hgt
    rw [h₁.1] at hz
    exact False.elim (one_ne_zero hz)

/-- Nonzero scalar action `(c, p) ↦ c • p` on `(ZMod 5)^d`. -/
def unitScale {d : ℕ} (c : (ZMod 5)ˣ) (p : Vec5 d) : Vec5 d :=
  fun i => c.val * p i

theorem unitScale_injective {d : ℕ} {c₁ c₂ : (ZMod 5)ˣ} {p₁ p₂ : Vec5 d}
    (hp₁ : IsCanonicalDir p₁) (hp₂ : IsCanonicalDir p₂)
    (heq : unitScale c₁ p₁ = unitScale c₂ p₂) : c₁ = c₂ ∧ p₁ = p₂ := by
  obtain ⟨m₁, hm₁, hgt₁⟩ := hp₁
  obtain ⟨m₂, hm₂, hgt₂⟩ := hp₂
  have hm : m₁ = m₂ := by
    rcases lt_trichotomy m₁ m₂ with hlt | hsame | hgt
    · have hval := congrFun heq m₂
      simp only [unitScale, hgt₁ m₂ hlt, hm₂, mul_zero, mul_one] at hval
      exact False.elim (c₂.ne_zero hval.symm)
    · exact hsame
    · have hval := congrFun heq m₁
      simp only [unitScale, hm₁, hgt₂ m₁ hgt, mul_one, mul_zero] at hval
      exact False.elim (c₁.ne_zero hval)
  subst hm
  have hc_val : c₁.val = c₂.val := by
    have hval := congrFun heq m₁
    simpa [unitScale, hm₁, hm₂] using hval
  have hc : c₁ = c₂ := Units.ext hc_val
  subst hc
  refine ⟨rfl, ?_⟩
  funext i
  have hval := congrFun heq i
  exact mul_left_cancel₀ c₁.ne_zero hval

/-- Every nonzero vector `v : Fin d → ZMod 5` factors into a unit scalar and a canonical direction. -/
theorem exists_unit_canonDir_of_ne_zero {d : ℕ} {v : Vec5 d} (hv : v ≠ 0) :
    ∃ (c : (ZMod 5)ˣ) (p : Vec5 d), p ∈ canonDirs d ∧ v = unitScale c p := by
  have hnonempty : (Finset.univ.filter (fun i : Fin d => v i ≠ 0)).Nonempty := by
    by_contra hemp
    rw [Finset.not_nonempty_iff_eq_empty] at hemp
    apply hv
    funext i
    by_contra hvi
    have : i ∈ (∅ : Finset (Fin d)) := hemp ▸ Finset.mem_filter.mpr ⟨Finset.mem_univ i, hvi⟩
    simp at this
  let S := Finset.univ.filter (fun i : Fin d => v i ≠ 0)
  let m := S.max' hnonempty
  have hm_mem : m ∈ S := Finset.max'_mem S hnonempty
  have hvm : v m ≠ 0 := (Finset.mem_filter.mp hm_mem).2
  let c : (ZMod 5)ˣ := Units.mk0 (v m) hvm
  let p : Vec5 d := fun i => (v m)⁻¹ * v i
  refine ⟨c, p, ?_, ?_⟩
  · rw [mem_canonDirs]
    refine ⟨m, inv_mul_cancel₀ hvm, ?_⟩
    intro j hmj
    have hj_not : j ∉ S := fun hj => not_lt_of_ge (Finset.le_max' S j hj) hmj
    have hvj : v j = 0 := by
      by_contra hne
      exact hj_not (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hne⟩)
    simp [p, hvj]
  · funext i
    simp [unitScale, c, p, mul_inv_cancel_left₀ hvm]

/-- **Unique Projective Factorization:**
Every nonzero `v : Fin d → ZMod 5` admits a unique pair `(c, p)` with `c : Units (ZMod 5)`
and `p ∈ canonDirs d` such that `v = c.val • p`. -/
theorem existsUnique_unit_smul_canonDir {d : ℕ} {v : Vec5 d} (hv : v ≠ 0) :
    ∃! cp : (ZMod 5)ˣ × Vec5 d, cp.2 ∈ canonDirs d ∧ v = cp.1.val • cp.2 := by
  obtain ⟨c, p, hp, hvp⟩ := exists_unit_canonDir_of_ne_zero hv
  refine ⟨(c, p), ⟨hp, hvp⟩, ?_⟩
  rintro ⟨c', p'⟩ ⟨hp', hvp'⟩
  have hinj := unitScale_injective (mem_canonDirs.mp hp') (mem_canonDirs.mp hp)
    (hvp'.symm.trans hvp)
  exact Prod.ext hinj.1 hinj.2

private theorem card_units_zmod5 : Fintype.card (ZMod 5)ˣ = 4 := by decide

private theorem card_vec5 (d : ℕ) : Fintype.card (Vec5 d) = 5 ^ d := by
  rw [Fintype.card_fun, ZMod.card 5, Fintype.card_fin]

/-- **Cardinality of Canonical Projective Directions (`|(F_5^d \ {0}) / F_5^×| = (5^d - 1) / 4`):**
`4 * (canonDirs d).card + 1 = 5 ^ d` for every dimension `d : ℕ`. -/
theorem card_canonDirs (d : ℕ) : 4 * (canonDirs d).card + 1 = 5 ^ d := by
  let lhsSet : Finset ((ZMod 5)ˣ × Vec5 d) := (Finset.univ : Finset (ZMod 5)ˣ) ×ˢ canonDirs d
  let rhsSet : Finset (Vec5 d) := (Finset.univ : Finset (Vec5 d)).erase 0
  have hbij : lhsSet.card = rhsSet.card := by
    apply Finset.card_bij (fun cp _ => unitScale cp.1 cp.2)
    · rintro ⟨c, p⟩ hcp
      have hp : p ∈ canonDirs d := (Finset.mem_product.mp hcp).2
      rw [Finset.mem_erase]
      refine ⟨?_, Finset.mem_univ _⟩
      intro h0
      apply canonDir_ne_zero hp
      funext i
      have hi := congrFun h0 i
      simp only [unitScale, Pi.zero_apply] at hi
      exact (mul_eq_zero.mp hi).resolve_left c.ne_zero
    · rintro ⟨c₁, p₁⟩ h₁ ⟨c₂, p₂⟩ h₂ heq
      have hp₁ := mem_canonDirs.mp (Finset.mem_product.mp h₁).2
      have hp₂ := mem_canonDirs.mp (Finset.mem_product.mp h₂).2
      obtain ⟨hc, hp⟩ := unitScale_injective hp₁ hp₂ heq
      exact Prod.ext hc hp
    · intro v hv
      have hv0 : v ≠ 0 := (Finset.mem_erase.mp hv).1
      obtain ⟨c, p, hp, hvp⟩ := exists_unit_canonDir_of_ne_zero hv0
      exact ⟨(c, p), Finset.mem_product.mpr ⟨Finset.mem_univ c, hp⟩, hvp.symm⟩
  have hlhs : lhsSet.card = 4 * (canonDirs d).card := by
    rw [Finset.card_product, Finset.card_univ, card_units_zmod5]
  have hrhs : rhsSet.card + 1 = 5 ^ d := by
    rw [Finset.card_erase_add_one (Finset.mem_univ (0 : Vec5 d)), Finset.card_univ, card_vec5]
  omega

/-- **Top-Coordinate Projective Pruning (`canonDir_top_digit_zero_or_one`):**
For every dimension `n + 1 ≥ 1` and every canonical projective direction `p ∈ canonDirs (n + 1)`,
its top coordinate `p (Fin.last n)` is either `0` or `1` (never `2`, `3`, or `4`),
formally justifying pruning branches `{2, 3, 4}` at the final radix-5 butterfly stage. -/
theorem canonDir_top_digit_zero_or_one {n : ℕ} {p : Vec5 (n + 1)} (hp : p ∈ canonDirs (n + 1)) :
    (p (Fin.last n) = 0 ∨ p (Fin.last n) = 1) ∧
    p (Fin.last n) ≠ 2 ∧ p (Fin.last n) ≠ 3 ∧ p (Fin.last n) ≠ 4 := by
  rw [mem_canonDirs] at hp
  obtain ⟨m, hm1, hgt⟩ := hp
  have h01 : p (Fin.last n) = 0 ∨ p (Fin.last n) = 1 := by
    rcases lt_or_eq_of_le (Fin.le_last m) with hlt | heq
    · exact Or.inl (hgt (Fin.last n) hlt)
    · rw [← heq, hm1]
      exact Or.inr rfl
  refine ⟨h01, ?_, ?_, ?_⟩ <;>
    (rcases h01 with h0 | h1 <;> [rw [h0]; rw [h1]] <;> decide)

/-! ## Part 2: Hyperplane Fibres, Orthogonality Counts & Exact Incidence Inversion -/

/-- Standard `ZMod 5` dot pairing `⟨p, x⟩ = ∑ i, p_i x_i`. -/
def dot5 {d : ℕ} (p x : Vec5 d) : ZMod 5 :=
  ∑ i : Fin d, p i * x i

theorem dot5_comm {d : ℕ} (p x : Vec5 d) : dot5 p x = dot5 x p := by
  unfold dot5
  exact Finset.sum_congr rfl (fun i _ => mul_comm (p i) (x i))

@[simp] theorem dot5_zero_right {d : ℕ} (p : Vec5 d) : dot5 p 0 = 0 := by
  simp [dot5]

@[simp] theorem dot5_zero_left {d : ℕ} (x : Vec5 d) : dot5 0 x = 0 := by
  simp [dot5]

theorem dot5_sub_right {d : ℕ} (p x y : Vec5 d) :
    dot5 p (x - y) = dot5 p x - dot5 p y := by
  unfold dot5
  simp only [Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

theorem dot5_unitScale_left {d : ℕ} (c : (ZMod 5)ˣ) (p x : Vec5 d) :
    dot5 (unitScale c p) x = c.val * dot5 p x := by
  unfold dot5 unitScale
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => mul_assoc c.val (p i) (x i))

private theorem coord_zero_card {d : ℕ} (i₀ : Fin d) :
    (Finset.univ.filter (fun y : Vec5 d => y i₀ = 0)).card = 5 ^ (d - 1) := by
  let S₀ := Finset.univ.filter (fun y : Vec5 d => y i₀ = 0)
  have hprod : ((Finset.univ : Finset (ZMod 5)) ×ˢ S₀).card =
      (Finset.univ : Finset (Vec5 d)).card := by
    apply Finset.card_bij (fun cy _ => Function.update cy.2 i₀ cy.1)
    · intro cy _
      exact Finset.mem_univ (Function.update cy.2 i₀ cy.1)
    · rintro ⟨c₁, y₁⟩ h₁ ⟨c₂, y₂⟩ h₂ heq
      have hy₁ : y₁ i₀ = 0 := (Finset.mem_filter.mp (Finset.mem_product.mp h₁).2).2
      have hy₂ : y₂ i₀ = 0 := (Finset.mem_filter.mp (Finset.mem_product.mp h₂).2).2
      have hc : c₁ = c₂ := by
        have h0 := congrFun heq i₀
        simpa using h0
      have hy : y₁ = y₂ := by
        funext j
        by_cases hj : j = i₀
        · subst hj; rw [hy₁, hy₂]
        · have hj' := congrFun heq j
          simpa [hj] using hj'
      exact Prod.ext hc hy
    · intro x _
      refine ⟨(x i₀, Function.update x i₀ 0),
        Finset.mem_product.mpr ⟨Finset.mem_univ _,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, Function.update_self i₀ 0 x⟩⟩, ?_⟩
      funext j
      by_cases hj : j = i₀
      · subst hj; simp
      · simp [hj]
  rw [Finset.card_product, Finset.card_univ, ZMod.card 5, Finset.card_univ, card_vec5] at hprod
  have hd : 1 ≤ d := Nat.succ_le_of_lt (Nat.zero_lt_of_lt i₀.isLt)
  have hpow : 5 ^ d = 5 * 5 ^ (d - 1) := by
    conv_lhs => rw [← Nat.sub_add_cancel hd]
    rw [pow_succ']
  rw [hpow] at hprod
  exact Nat.eq_of_mul_eq_mul_left (by decide : 0 < 5) hprod

/-- Every nonzero linear functional `dot5 u · = t` over `(ZMod 5)^d` has fibre size `5^(d - 1)`. -/
theorem dot5_fibre_card_of_ne_zero {d : ℕ} {u : Vec5 d} (hu : u ≠ 0) (t : ZMod 5) :
    (Finset.univ.filter (fun x : Vec5 d => dot5 u x = t)).card = 5 ^ (d - 1) := by
  have hex : ∃ i₀ : Fin d, u i₀ ≠ 0 := by
    by_contra hnone
    push_neg at hnone
    exact hu (funext hnone)
  obtain ⟨i₀, hui₀⟩ := hex
  let F := Finset.univ.filter (fun x : Vec5 d => dot5 u x = t)
  let S₀ := Finset.univ.filter (fun y : Vec5 d => y i₀ = 0)
  let rest (y : Vec5 d) : ZMod 5 := ∑ j ∈ Finset.univ.erase i₀, u j * y j
  have hrest_update (z : Vec5 d) (v : ZMod 5) :
      rest (Function.update z i₀ v) = rest z := by
    apply Finset.sum_congr rfl
    intro j hj
    have hjne : j ≠ i₀ := (Finset.mem_erase.mp hj).1
    simp [Function.update_of_ne hjne]
  have hdot_split (z : Vec5 d) : dot5 u z = u i₀ * z i₀ + rest z := by
    unfold dot5 rest
    exact (Finset.add_sum_erase Finset.univ (fun j => u j * z j) (Finset.mem_univ i₀)).symm
  have hbij : F.card = S₀.card := by
    apply Finset.card_bij (fun x _ => Function.update x i₀ 0)
    · intro x _
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Function.update_self i₀ 0 x⟩
    · intro x₁ hx₁ x₂ hx₂ heq
      have ht₁ : dot5 u x₁ = t := (Finset.mem_filter.mp hx₁).2
      have ht₂ : dot5 u x₂ = t := (Finset.mem_filter.mp hx₂).2
      have hrest_eq : rest x₁ = rest x₂ := by
        rw [← hrest_update x₁ 0, heq, hrest_update x₂ 0]
      have hxi₀ : x₁ i₀ = x₂ i₀ := by
        have h12 : u i₀ * x₁ i₀ + rest x₁ = u i₀ * x₂ i₀ + rest x₂ := by
          rw [← hdot_split x₁, ← hdot_split x₂, ht₁, ht₂]
        rw [hrest_eq] at h12
        exact mul_left_cancel₀ hui₀ (add_right_cancel h12)
      funext j
      by_cases hj : j = i₀
      · subst hj; exact hxi₀
      · have hj' := congrFun heq j
        simpa [hj] using hj'
    · intro y hy
      have hy0 : y i₀ = 0 := (Finset.mem_filter.mp hy).2
      let x := Function.update y i₀ ((u i₀)⁻¹ * (t - rest y))
      refine ⟨x, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, ?_⟩
      · dsimp [x]
        rw [hdot_split, Function.update_self, hrest_update, mul_inv_cancel_left₀ hui₀, sub_add_cancel]
      · funext j
        dsimp [x]
        by_cases hj : j = i₀
        · subst hj; simp [hy0]
        · simp [hj]
  rw [hbij, coord_zero_card i₀]

/-- **Hyperplane Fibre Cardinality (`hyperplane_fibre_card`):**
For every canonical direction `p ∈ canonDirs d` and every phase residue `t : ZMod 5`,
the affine hyperplane `{x ∈ (ZMod 5)^d | dot5 p x = t}` has exact cardinality `5^(d - 1)`. -/
theorem hyperplane_fibre_card {d : ℕ} {p : Vec5 d} (hp : p ∈ canonDirs d) (t : ZMod 5) :
    (Finset.univ.filter (fun x : Vec5 d => dot5 p x = t)).card = 5 ^ (d - 1) :=
  dot5_fibre_card_of_ne_zero (canonDir_ne_zero hp) t

/-- **Canonical Direction Orthogonality Counts (`orthogonality_canonDirs`):**
1. At `x = 0`, `dot5 p 0 = 0` for every `p ∈ canonDirs d`.
2. For every `x ≠ 0` (`d ≥ 1`), exactly `mu5 d = (5^(d-1) - 1) / 4` canonical directions
   satisfy `dot5 p x = 0`, and `(canonDirs d).card - mu5 d = 5^(d - 1) = q5 d`. -/
theorem orthogonality_canonDirs {d : ℕ} (hd : 1 ≤ d) :
    (∀ p ∈ canonDirs d, dot5 p 0 = 0) ∧
    (∀ x : Vec5 d, x ≠ 0 →
      ((canonDirs d).filter (fun p => dot5 p x = 0)).card = mu5 d ∧
      (canonDirs d).card - mu5 d = 5 ^ (d - 1)) := by
  refine ⟨fun p _ => dot5_zero_right p, ?_⟩
  intro x hx
  let P₀ := (canonDirs d).filter (fun p => dot5 p x = 0)
  let V₀ := (Finset.univ.filter (fun v : Vec5 d => dot5 v x = 0)).erase 0
  have hbij : ((Finset.univ : Finset (ZMod 5)ˣ) ×ˢ P₀).card = V₀.card := by
    apply Finset.card_bij (fun cp _ => unitScale cp.1 cp.2)
    · rintro ⟨c, p⟩ hcp
      have hpP : p ∈ P₀ := (Finset.mem_product.mp hcp).2
      have hp : p ∈ canonDirs d := (Finset.mem_filter.mp hpP).1
      have hp0 : dot5 p x = 0 := (Finset.mem_filter.mp hpP).2
      rw [Finset.mem_erase, Finset.mem_filter]
      refine ⟨?_, Finset.mem_univ _, ?_⟩
      · intro h0
        apply canonDir_ne_zero hp
        funext i
        have hi := congrFun h0 i
        simp only [unitScale, Pi.zero_apply] at hi
        exact (mul_eq_zero.mp hi).resolve_left c.ne_zero
      · rw [dot5_unitScale_left, hp0, mul_zero]
    · rintro ⟨c₁, p₁⟩ h₁ ⟨c₂, p₂⟩ h₂ heq
      have hp₁ := mem_canonDirs.mp (Finset.mem_filter.mp (Finset.mem_product.mp h₁).2).1
      have hp₂ := mem_canonDirs.mp (Finset.mem_filter.mp (Finset.mem_product.mp h₂).2).1
      obtain ⟨hc, hp⟩ := unitScale_injective hp₁ hp₂ heq
      exact Prod.ext hc hp
    · intro v hv
      have hv0 : v ≠ 0 := (Finset.mem_erase.mp hv).1
      have hvd : dot5 v x = 0 := (Finset.mem_filter.mp (Finset.mem_erase.mp hv).2).2
      obtain ⟨c, p, hp, hvp⟩ := exists_unit_canonDir_of_ne_zero hv0
      have hpd : dot5 p x = 0 := by
        rw [hvp, dot5_unitScale_left] at hvd
        exact (mul_eq_zero.mp hvd).resolve_left c.ne_zero
      exact ⟨(c, p), Finset.mem_product.mpr ⟨Finset.mem_univ c,
        Finset.mem_filter.mpr ⟨hp, hpd⟩⟩, hvp.symm⟩
  rw [Finset.card_product, Finset.card_univ, card_units_zmod5] at hbij
  have hzero_mem : (0 : Vec5 d) ∈ Finset.univ.filter (fun v : Vec5 d => dot5 v x = 0) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ 0, dot5_zero_left x⟩
  have hV₀ : V₀.card + 1 = 5 ^ (d - 1) := by
    rw [Finset.card_erase_add_one hzero_mem]
    have hsym : Finset.univ.filter (fun v : Vec5 d => dot5 v x = 0) =
        Finset.univ.filter (fun v : Vec5 d => dot5 x v = 0) := by
      ext v; simp [dot5_comm]
    rw [hsym, dot5_fibre_card_of_ne_zero hx 0]
  have h4P : 4 * P₀.card + 1 = 5 ^ (d - 1) := by omega
  have hmu : P₀.card = mu5 d := by
    unfold mu5
    omega
  have hcanon := card_canonDirs d
  have hpow : 5 ^ d = 5 * 5 ^ (d - 1) := by
    conv_lhs => rw [← Nat.sub_add_cancel hd]
    rw [pow_succ']
  refine ⟨hmu, ?_⟩
  omega

/-- **Row-Baseline Annihilation (`row_baseline_annihilated`):**
Over any `CommRing R`, a constant spatial row `x ↦ u_i` evaluates to identical sums on every
hyperplane slice `dot5 p x = t` and `dot5 p x = 0`, so their slice difference vanishes identically. -/
theorem row_baseline_annihilated {R : Type*} [CommRing R] {d : ℕ}
    (u_i : R) {p : Vec5 d} (hp : p ∈ canonDirs d) (t : ZMod 5) :
    (∑ _x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 p x = t), u_i) -
      (∑ _x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 p x = 0), u_i) = 0 := by
  simp only [Finset.sum_const, hyperplane_fibre_card hp t, hyperplane_fibre_card hp 0, sub_self]

/-- Total sum `T(f) = ∑ x, f(x)` over `(ZMod 5)^d`. -/
def totalSum {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) : R :=
  ∑ x : Vec5 d, f x

/-- Hyperplane slice sum `H_f(p, t) = ∑_{dot5 p x = t} f(x)`. -/
def sliceSum {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) (p : Vec5 d) (t : ZMod 5) : R :=
  ∑ x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 p x = t), f x

/-- Backprojected incidence pool `pooled_f(y) = ∑_{p ∈ canonDirs d} H_f(p, dot5 p y)`. -/
def pooled {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) (y : Vec5 d) : R :=
  ∑ p ∈ canonDirs d, sliceSum f p (dot5 p y)

/-- **Exact Closed-Form Hyperplane-Incidence Inversion (`incidence_inversion_exact`):**
Over every `CommRing R` and every dimension `d ≥ 1`, backprojecting hyperplane slice sums
across `canonDirs d` and subtracting `μ_d * totalSum f` recovers `5^(d - 1) * f(y)` at every `y`. -/
theorem incidence_inversion_exact {R : Type*} [CommRing R] {d : ℕ} (hd : 1 ≤ d)
    (f : Vec5 d → R) (y : Vec5 d) :
    pooled f y - (mu5 d : R) * totalSum f = ((5 ^ (d - 1) : ℕ) : R) * f y := by
  have horth := orthogonality_canonDirs hd
  have hcanon_eq : (canonDirs d).card = mu5 d + 5 ^ (d - 1) := by
    have hx_ex : ∃ z : Vec5 d, z ≠ 0 := by
      refine ⟨fun _ => 1, ?_⟩
      intro h0
      have h10 := congrFun h0 ⟨0, Nat.pos_of_ne_zero (by omega)⟩
      exact one_ne_zero h10
    obtain ⟨z, hz⟩ := hx_ex
    have hsub := (horth.2 z hz).2
    have hle : mu5 d ≤ (canonDirs d).card := by
      rw [← (horth.2 z hz).1]
      exact Finset.card_filter_le _ _
    omega
  have hpool : pooled f y =
      ∑ x : Vec5 d, (((canonDirs d).filter (fun p => dot5 p (x - y) = 0)).card : R) * f x := by
    unfold pooled sliceSum
    simp_rw [Finset.sum_filter]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro x _
    have hiff : ∀ p : Vec5 d, (dot5 p x = dot5 p y) ↔ (dot5 p (x - y) = 0) := by
      intro p
      rw [dot5_sub_right, sub_eq_zero]
    simp_rw [hiff]
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
  rw [hpool]
  have hterm : ∀ x : Vec5 d,
      (((canonDirs d).filter (fun p => dot5 p (x - y) = 0)).card : R) * f x =
      (mu5 d : R) * f x + (if x = y then ((5 ^ (d - 1) : ℕ) : R) * f x else 0) := by
    intro x
    by_cases hxy : x = y
    · subst hxy
      have hall : (canonDirs d).filter (fun p => dot5 p (x - x) = 0) = canonDirs d := by
        rw [sub_self]
        apply Finset.filter_eq_self.mpr
        intro p hp
        exact horth.1 p hp
      rw [hall, hcanon_eq, if_pos rfl]
      push_cast
      ring
    · have hne : x - y ≠ 0 := sub_ne_zero.mpr hxy
      rw [(horth.2 (x - y) hne).1, if_neg hxy, add_zero]
  simp_rw [hterm]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum]
  simp only [totalSum, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  ring

/-! ## Part 3: Exact Four-Term Hybrid Affine-Incidence Matrix Product -/

/-- **Exact Four-Term Hybrid Matrix Multiplication Identity (`four_term_hybrid_matmul_exact`):**
Over any `CommRing R`, if `A = u 1^T + 1 v^T + C * R_mat + E`, then `(A * B)_{i, j}` decomposes
into the row-baseline column sum, column-baseline inner product, factored incidence product
`(C * (R_mat * B))_{i, j}`, and sparse residual product `(E * B)_{i, j}`. -/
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
      (E * B) i j := by
  subst hA
  simp only [Matrix.add_mul, Matrix.mul_assoc, Matrix.add_apply]
  congr 2
  simp only [Matrix.mul_apply, Matrix.of_apply, add_mul, Finset.sum_add_distrib, ← Finset.mul_sum]

/-! ## Part 4: Exact Blind Slice-Mode Recovery Sufficient Condition Theorems -/

/-- Joint hyperplane projection linear map `x ↦ (dot5 (p 0) x, ..., dot5 (p (k - 1)) x)`. -/
def jointProjMap {d k : ℕ} (p : Fin k → Vec5 d) : Vec5 d →ₗ[ZMod 5] (Fin k → ZMod 5) where
  toFun x r := dot5 (p r) x
  map_add' x y := by
    funext r
    simp [dot5, mul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    funext r
    simp only [dot5, Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)

/-- Every `F_5`-linearly independent family `p : Fin k → Vec5 d` induces a surjective
joint hyperplane projection `jointProjMap p : Vec5 d →ₗ[ZMod 5] (Fin k → ZMod 5)`. -/
theorem jointProjMap_surjective_of_linearIndependent {d k : ℕ} {p : Fin k → Vec5 d}
    (hp : LinearIndependent (ZMod 5) p) :
    Function.Surjective (jointProjMap p) := by
  intro w
  let W := Submodule.span (ZMod 5) (Set.range p)
  let b : Module.Basis (Fin k) (ZMod 5) W := Module.Basis.span hp
  have hker : W.subtype.ker = ⊥ := Submodule.ker_subtype W
  obtain ⟨ret, hret⟩ := LinearMap.exists_leftInverse_of_injective W.subtype hker
  let fW : W →ₗ[ZMod 5] ZMod 5 :=
    { toFun := fun z => ∑ r : Fin k, (b.repr z r) * w r
      map_add' := fun z₁ z₂ => by
        simp [add_mul, Finset.sum_add_distrib]
      map_smul' := fun c z => by
        simp only [map_smul, Finsupp.coe_smul, Pi.smul_apply, smul_eq_mul,
          RingHom.id_apply, Finset.mul_sum]
        exact Finset.sum_congr rfl (fun _ _ => by ring) }
  let f : Vec5 d →ₗ[ZMod 5] ZMod 5 := fW.comp ret
  let eBasis (i : Fin d) : Vec5 d := fun j => if j = i then 1 else 0
  let x : Vec5 d := fun i => f (eBasis i)
  refine ⟨x, ?_⟩
  funext r
  have hpr_eq : (∑ i : Fin d, p r i • eBasis i) = p r := by
    funext j
    simp [eBasis, Finset.sum_apply]
  have hdot : dot5 (p r) x = f (p r) := by
    calc dot5 (p r) x
        = ∑ i : Fin d, p r i * f (eBasis i) := rfl
      _ = ∑ i : Fin d, f (p r i • eBasis i) := by
            apply Finset.sum_congr rfl
            intro i _
            rw [f.map_smul, smul_eq_mul]
      _ = f (∑ i : Fin d, p r i • eBasis i) := (map_sum f _ _).symm
      _ = f (p r) := by rw [hpr_eq]
  change dot5 (p r) x = w r
  rw [hdot]
  have hmem : p r ∈ W := Submodule.subset_span ⟨r, rfl⟩
  have hret_pr : ret (p r) = ⟨p r, hmem⟩ := by
    have h1 := LinearMap.congr_fun hret ⟨p r, hmem⟩
    simpa using h1
  have hb_pr : (⟨p r, hmem⟩ : W) = b r :=
    (Module.Basis.span_apply hp r).symm
  dsimp [f, fW]
  rw [hret_pr, hb_pr]
  simp [Module.Basis.repr_self, Finsupp.single_apply]

/-- Every surjective linear map `L : Vec5 d →ₗ[ZMod 5] (Fin k → ZMod 5)` satisfies `k ≤ d`
and has constant fiber cardinality `5^(d - k)` at every target tuple `w : Fin k → ZMod 5`. -/
theorem surjective_linear_fiber_card {d k : ℕ}
    (L : Vec5 d →ₗ[ZMod 5] (Fin k → ZMod 5)) (hL : Function.Surjective L)
    (w : Fin k → ZMod 5) :
    k ≤ d ∧ (Finset.univ.filter (fun x : Vec5 d => L x = w)).card = 5 ^ (d - k) := by
  let K₀ := Finset.univ.filter (fun z : Vec5 d => L z = 0)
  have hfib_eq : ∀ u : Fin k → ZMod 5,
      (Finset.univ.filter (fun x : Vec5 d => L x = u)).card = K₀.card := by
    intro u
    obtain ⟨x₀, hx₀⟩ := hL u
    symm
    apply Finset.card_bij (fun z _ => z + x₀)
    · intro z hz
      have hz0 : L z = 0 := (Finset.mem_filter.mp hz).2
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      rw [map_add, hz0, hx₀, zero_add]
    · intro z₁ _ z₂ _ heq
      exact add_right_cancel heq
    · intro x hx
      have hxu : L x = u := (Finset.mem_filter.mp hx).2
      refine ⟨x - x₀, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, sub_add_cancel x x₀⟩
      rw [map_sub, hxu, hx₀, sub_self]
  have hpart : (Finset.univ : Finset (Vec5 d)).card =
      ∑ u : (Fin k → ZMod 5), (Finset.univ.filter (fun x : Vec5 d => L x = u)).card :=
    Finset.card_eq_sum_card_fiberwise (fun x _ => Finset.mem_univ (L x))
  simp_rw [hfib_eq] at hpart
  simp only [Finset.sum_const, Finset.card_univ, card_vec5, smul_eq_mul] at hpart
  have h0_mem : (0 : Vec5 d) ∈ K₀ :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ 0, map_zero L⟩
  have hK_pos : 1 ≤ K₀.card := Finset.card_pos.mpr ⟨0, h0_mem⟩
  have hpow_le : 5 ^ k ≤ 5 ^ d := by
    calc 5 ^ k = 5 ^ k * 1 := (Nat.mul_one _).symm
      _ ≤ 5 ^ k * K₀.card := Nat.mul_le_mul_left _ hK_pos
      _ = 5 ^ d := hpart.symm
  have hkd : k ≤ d := (Nat.pow_le_pow_iff_right (by decide : 1 < 5)).mp hpow_le
  have hpow_split : 5 ^ d = 5 ^ k * 5 ^ (d - k) := by
    rw [← pow_add, Nat.add_sub_of_le hkd]
  rw [hpow_split] at hpart
  have hK_card : K₀.card = 5 ^ (d - k) :=
    (Nat.eq_of_mul_eq_mul_left (by positivity : 0 < 5 ^ k) hpart).symm
  exact ⟨hkd, (hfib_eq w).trans hK_card⟩

/-- Surjective joint hyperplane slicing: for any surjective `L : Vec5 d →ₗ[ZMod 5] (Fin (m + 1) → ZMod 5)`,
every target slice `t : ZMod 5` and every joint nuisance tuple `u : Fin m → ZMod 5` determine a fiber
of exact constant cardinality `5^(d - (m + 1))`, independent of `t`. -/
theorem surjective_hyperplane_joint_fiber_card {d m : ℕ}
    (L : Vec5 d →ₗ[ZMod 5] (Fin (m + 1) → ZMod 5)) (hL : Function.Surjective L)
    (t : ZMod 5) (u : Fin m → ZMod 5) :
    m + 1 ≤ d ∧
    (Finset.univ.filter (fun x : Vec5 d => L x 0 = t ∧ ∀ r : Fin m, L x r.succ = u r)).card =
      5 ^ (d - (m + 1)) := by
  have hiff : ∀ x : Vec5 d,
      (L x 0 = t ∧ ∀ r : Fin m, L x r.succ = u r) ↔ L x = Fin.cons t u := by
    intro x
    constructor
    · rintro ⟨h0, hsucc⟩
      funext idx
      refine Fin.cases ?_ ?_ idx
      · simpa using h0
      · intro r
        simpa using hsucc r
    · intro heq
      refine ⟨?_, ?_⟩
      · have h0 := congrFun heq 0
        simpa using h0
      · intro r
        have hr := congrFun heq r.succ
        simpa using hr
  simp_rw [hiff]
  exact surjective_linear_fiber_card L hL (Fin.cons t u)

/-- **Joint Linear Independence Uniform Hyperplane Slicing (`linearIndep_hyperplane_joint_fiber_card`):**
Given `m + 1` linearly independent direction vectors `p : Fin (m + 1) → Vec5 d`, for EVERY target
slice `t : ZMod 5` and EVERY joint nuisance tuple `u : Fin m → ZMod 5`, the joint affine fiber
`{x ∈ (ZMod 5)^d | dot5 (p 0) x = t ∧ ∀ r, dot5 (p r.succ) x = u r}` has exact constant
cardinality `5^(d - (m + 1))` — completely independent of `t` and `u`. -/
theorem linearIndep_hyperplane_joint_fiber_card {d m : ℕ} {p : Fin (m + 1) → Vec5 d}
    (hp : LinearIndependent (ZMod 5) p) (t : ZMod 5) (u : Fin m → ZMod 5) :
    m + 1 ≤ d ∧
    (Finset.univ.filter
      (fun x : Vec5 d => dot5 (p 0) x = t ∧ ∀ r : Fin m, dot5 (p r.succ) x = u r)).card =
      5 ^ (d - (m + 1)) :=
  surjective_hyperplane_joint_fiber_card (jointProjMap p)
    (jointProjMap_surjective_of_linearIndependent hp) t u

/-- Hyperplane slice `{x ∈ (ZMod 5)^d | dot5 p₀ x = t}` of a target direction `p₀`. -/
def hyperplaneSlice {d : ℕ} (p₀ : Vec5 d) (t : ZMod 5) : Finset (Vec5 d) :=
  Finset.univ.filter (fun x : Vec5 d => dot5 p₀ x = t)

/-- **Exact Slice-Invariance of Nuisance Value Counts (`linearIndep_nuisance_slice_count_eq`):**
When `p : Fin (m + 1) → Vec5 d` is `F_5`-linearly independent, for any nuisance tap profiles
`g : Fin m → ZMod 5 → R` (over `[AddCommMonoid R] [DecidableEq R]`) and any value `v : R`,
the count of points `x ∈ hyperplaneSlice (p 0) t` achieving nuisance sum `∑ r, g r (dot5 (p r.succ) x) = v`
equals `#{u : Fin m → ZMod 5 | ∑ r, g r (u r) = v} * 5^(d - (m + 1))` — identically equal across
all five target slices `t ∈ ZMod 5`. -/
theorem linearIndep_nuisance_slice_count_eq {R : Type*} [AddCommMonoid R] [DecidableEq R]
    {d m : ℕ} {p : Fin (m + 1) → Vec5 d} (hp : LinearIndependent (ZMod 5) p)
    (g : Fin m → ZMod 5 → R) (t : ZMod 5) (v : R) :
    ((hyperplaneSlice (p 0) t).filter
      (fun x : Vec5 d => (∑ r : Fin m, g r (dot5 (p r.succ) x)) = v)).card =
    (Finset.univ.filter (fun u : Fin m → ZMod 5 => (∑ r : Fin m, g r (u r)) = v)).card *
      5 ^ (d - (m + 1)) := by
  let S_tv := (hyperplaneSlice (p 0) t).filter
    (fun x : Vec5 d => (∑ r : Fin m, g r (dot5 (p r.succ) x)) = v)
  let U_v := Finset.univ.filter (fun u : Fin m → ZMod 5 => (∑ r : Fin m, g r (u r)) = v)
  let projNuis (x : Vec5 d) : Fin m → ZMod 5 := fun r => dot5 (p r.succ) x
  have hmaps : ∀ x ∈ S_tv, projNuis x ∈ U_v := by
    intro x hx
    have hxv : (∑ r : Fin m, g r (dot5 (p r.succ) x)) = v := (Finset.mem_filter.mp hx).2
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hxv⟩
  have hpart : S_tv.card =
      ∑ u ∈ U_v, (S_tv.filter (fun x => projNuis x = u)).card :=
    Finset.card_eq_sum_card_fiberwise hmaps
  have hfib : ∀ u ∈ U_v,
      (S_tv.filter (fun x => projNuis x = u)).card = 5 ^ (d - (m + 1)) := by
    intro u hu
    have huv : (∑ r : Fin m, g r (u r)) = v := (Finset.mem_filter.mp hu).2
    have hset : S_tv.filter (fun x => projNuis x = u) =
        Finset.univ.filter
          (fun x : Vec5 d => dot5 (p 0) x = t ∧ ∀ r : Fin m, dot5 (p r.succ) x = u r) := by
      ext x
      simp only [S_tv, hyperplaneSlice, projNuis, Finset.mem_filter, Finset.mem_univ,
        true_and, funext_iff]
      constructor
      · rintro ⟨⟨ht, _⟩, hall⟩
        exact ⟨ht, hall⟩
      · rintro ⟨ht, hall⟩
        refine ⟨⟨ht, ?_⟩, hall⟩
        simp_rw [hall]
        exact huv
    rw [hset]
    exact (linearIndep_hyperplane_joint_fiber_card hp t u).2
  rw [hpart, Finset.sum_congr rfl hfib, Finset.sum_const, smul_eq_mul]

/-- `m_star` is the strict unique mode of `f` on `S` iff every distinct value `w ≠ m_star`
has strictly smaller occurrence count in `S` than `m_star`. -/
def IsStrictModeOn {α R : Type*} [DecidableEq R] (S : Finset α) (f : α → R) (m_star : R) : Prop :=
  ∀ w : R, w ≠ m_star →
    (S.filter (fun x => f x = w)).card < (S.filter (fun x => f x = m_star)).card

theorem IsStrictModeOn.unique {α R : Type*} [DecidableEq R] {S : Finset α} {f : α → R}
    {m₁ m₂ : R} (h₁ : IsStrictModeOn S f m₁) (h₂ : IsStrictModeOn S f m₂) : m₁ = m₂ := by
  by_contra hne
  exact Nat.lt_asymm (h₁ m₂ (Ne.symm hne)) (h₂ m₁ hne)

/-- **Outlier-Immune `> 2r` Mode-Margin Recovery (`mode_unique_under_bounded_support_perturbation`):**
On any finite domain `S : Finset α`, if a baseline function `η : α → R` (over `[AddCommGroup R] [DecidableEq R]`)
attains `m_star` with strict count margin `> 2 * r` over every other value `v ≠ m_star`,
then for ANY slice scalar `c_t : R` and ANY outlier perturbation `ε : α → R` supported on at most
`r` points of `S` (`#{x ∈ S | ε x ≠ 0} ≤ r`, with **arbitrary** outlier magnitudes),
`c_t + m_star` is the strict unique mode of `x ↦ c_t + η x + ε x` on `S`. -/
theorem mode_unique_under_bounded_support_perturbation {α R : Type*}
    [AddCommGroup R] [DecidableEq R]
    (S : Finset α) (η ε : α → R) (m_star c_t : R) (r : ℕ)
    (hmargin : ∀ v : R, v ≠ m_star →
      (S.filter (fun x => η x = v)).card + 2 * r <
        (S.filter (fun x => η x = m_star)).card)
    (hsupp : (S.filter (fun x => ε x ≠ 0)).card ≤ r) :
    IsStrictModeOn S (fun x => c_t + η x + ε x) (c_t + m_star) := by
  classical
  unfold IsStrictModeOn
  intro w hw
  let y : α → R := fun x => c_t + η x + ε x
  change (S.filter (fun x => y x = w)).card < (S.filter (fun x => y x = c_t + m_star)).card
  have hsub_star :
      S.filter (fun x => η x = m_star) ⊆
        S.filter (fun x => y x = c_t + m_star) ∪
          S.filter (fun x => ε x ≠ 0) := by
    intro x hx
    rw [Finset.mem_filter] at hx
    rw [Finset.mem_union, Finset.mem_filter, Finset.mem_filter]
    by_cases hε : ε x = 0
    · left
      refine ⟨hx.1, ?_⟩
      dsimp [y]
      rw [hx.2, hε, add_zero]
    · right
      exact ⟨hx.1, hε⟩
  have hcard_star :
      (S.filter (fun x => η x = m_star)).card ≤
        (S.filter (fun x => y x = c_t + m_star)).card + r := by
    calc (S.filter (fun x => η x = m_star)).card
        ≤ (S.filter (fun x => y x = c_t + m_star) ∪
            S.filter (fun x => ε x ≠ 0)).card := Finset.card_le_card hsub_star
      _ ≤ (S.filter (fun x => y x = c_t + m_star)).card +
            (S.filter (fun x => ε x ≠ 0)).card := Finset.card_union_le _ _
      _ ≤ (S.filter (fun x => y x = c_t + m_star)).card + r :=
            Nat.add_le_add_left hsupp _
  let v : R := -c_t + w
  have hv : v ≠ m_star := by
    intro hvm
    apply hw
    dsimp [v] at hvm
    rw [← hvm, add_neg_cancel_left]
  have hsub_w :
      S.filter (fun x => y x = w) ⊆
        S.filter (fun x => η x = v) ∪ S.filter (fun x => ε x ≠ 0) := by
    intro x hx
    rw [Finset.mem_filter] at hx
    rw [Finset.mem_union, Finset.mem_filter, Finset.mem_filter]
    by_cases hε : ε x = 0
    · left
      refine ⟨hx.1, ?_⟩
      have h1 : c_t + η x = w := by simpa [y, hε] using hx.2
      dsimp [v]
      rw [← h1, neg_add_cancel_left]
    · right
      exact ⟨hx.1, hε⟩
  have hcard_w :
      (S.filter (fun x => y x = w)).card ≤
        (S.filter (fun x => η x = v)).card + r := by
    calc (S.filter (fun x => y x = w)).card
        ≤ (S.filter (fun x => η x = v) ∪ S.filter (fun x => ε x ≠ 0)).card :=
            Finset.card_le_card hsub_w
      _ ≤ (S.filter (fun x => η x = v)).card +
            (S.filter (fun x => ε x ≠ 0)).card := Finset.card_union_le _ _
      _ ≤ (S.filter (fun x => η x = v)).card + r := Nat.add_le_add_left hsupp _
  have hm := hmargin v hv
  omega

/-- **Exact Blind Slice-Mode Tap Recovery Theorem (`slice_mode_diff_recovers_tap_exact`):**
Suppose a row has `m + 1` `F_5`-linearly independent active directions `p : Fin (m + 1) → Vec5 d`,
row baseline `u_base : R`, target tap profile `c : ZMod 5 → R` along `p 0`, nuisance tap profiles
`g : Fin m → ZMod 5 → R` along `p 1, ..., p m`, and arbitrary sparse outlier entries `E : Vec5 d → R`
with at most `r` nonzeros on slice `t` and at most `r` nonzeros on slice `0`.
If the joint nuisance sum `u ↦ ∑ j, g j (u j)` attains mode `m_star` with fiber-scaled margin `> 2 * r`
(`#{u | ∑ j, g j (u j) = v} * 5^(d - (m + 1)) + 2 * r < #{u | ∑ j, g j (u j) = m_star} * 5^(d - (m + 1))`),
then on slice `t` and slice `0` the observed row `x ↦ u_base + c (dot5 (p 0) x) + ∑ j, g j (dot5 (p j.succ) x) + E x`
has strict unique modes `u_base + c t + m_star` and `u_base + c 0 + m_star`, and subtracting ANY
strict-mode witnesses `mode_t - mode_0` recovers `c t - c 0` **with zero error**. -/
theorem slice_mode_diff_recovers_tap_exact {R : Type*} [AddCommGroup R] [DecidableEq R]
    {d m : ℕ} {p : Fin (m + 1) → Vec5 d} (hp : LinearIndependent (ZMod 5) p)
    (u_base : R) (c : ZMod 5 → R) (g : Fin m → ZMod 5 → R) (E : Vec5 d → R)
    (m_star : R) (r : ℕ) (t : ZMod 5)
    (hmargin : ∀ v : R, v ≠ m_star →
      (Finset.univ.filter (fun u : Fin m → ZMod 5 => (∑ j : Fin m, g j (u j)) = v)).card *
        5 ^ (d - (m + 1)) + 2 * r <
      (Finset.univ.filter (fun u : Fin m → ZMod 5 => (∑ j : Fin m, g j (u j)) = m_star)).card *
        5 ^ (d - (m + 1)))
    (hsupp_t : ((hyperplaneSlice (p 0) t).filter (fun x => E x ≠ 0)).card ≤ r)
    (hsupp_0 : ((hyperplaneSlice (p 0) 0).filter (fun x => E x ≠ 0)).card ≤ r) :
    let η : Vec5 d → R := fun x => ∑ j : Fin m, g j (dot5 (p j.succ) x)
    let rowVal : Vec5 d → R := fun x => u_base + c (dot5 (p 0) x) + η x + E x
    IsStrictModeOn (hyperplaneSlice (p 0) t) rowVal (u_base + c t + m_star) ∧
    IsStrictModeOn (hyperplaneSlice (p 0) 0) rowVal (u_base + c 0 + m_star) ∧
    (∀ mode_t mode_0 : R,
      IsStrictModeOn (hyperplaneSlice (p 0) t) rowVal mode_t →
      IsStrictModeOn (hyperplaneSlice (p 0) 0) rowVal mode_0 →
      mode_t - mode_0 = c t - c 0) := by
  dsimp only
  let η : Vec5 d → R := fun x => ∑ j : Fin m, g j (dot5 (p j.succ) x)
  let rowVal : Vec5 d → R := fun x => u_base + c (dot5 (p 0) x) + η x + E x
  have hslice_mode : ∀ (s : ZMod 5),
      ((hyperplaneSlice (p 0) s).filter (fun x => E x ≠ 0)).card ≤ r →
      IsStrictModeOn (hyperplaneSlice (p 0) s) rowVal (u_base + c s + m_star) := by
    intro s hs_supp
    have hmarg_s : ∀ v : R, v ≠ m_star →
        ((hyperplaneSlice (p 0) s).filter (fun x => η x = v)).card + 2 * r <
          ((hyperplaneSlice (p 0) s).filter (fun x => η x = m_star)).card := by
      intro v hv
      rw [linearIndep_nuisance_slice_count_eq hp g s v,
        linearIndep_nuisance_slice_count_eq hp g s m_star]
      exact hmargin v hv
    have hpert := mode_unique_under_bounded_support_perturbation
      (hyperplaneSlice (p 0) s) η E m_star (u_base + c s) r hmarg_s hs_supp
    intro w hw
    have hfilt_eq : ∀ z : R,
        (hyperplaneSlice (p 0) s).filter (fun x => rowVal x = z) =
        (hyperplaneSlice (p 0) s).filter (fun x => (u_base + c s) + η x + E x = z) := by
      intro z
      apply Finset.filter_congr
      intro x hx
      have hxs : dot5 (p 0) x = s := (Finset.mem_filter.mp hx).2
      dsimp [rowVal]
      rw [hxs]
    rw [hfilt_eq w, hfilt_eq (u_base + c s + m_star)]
    exact hpert w hw
  have hmt := hslice_mode t hsupp_t
  have hm0 := hslice_mode 0 hsupp_0
  refine ⟨hmt, hm0, ?_⟩
  intro mode_t mode_0 hwt hw0
  rw [hwt.unique hmt, hw0.unique hm0]
  abel

/-! ## Part 5: Dependent-Subspace `F_5^d` Affine-Line Kernel Denoising (`m < d`) -/

private theorem dot5_add_smul_right {d : ℕ} (q x h : Vec5 d) (t : ZMod 5) :
    dot5 q (x + t • h) = dot5 q x + t * dot5 q h := by
  unfold dot5
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, Finset.sum_add_distrib,
    Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- **Canonical Projective Kernel Existence for Arbitrary Subspaces (`exists_canonDir_orth_subspace`):**
For ANY `m < d` active directions `p : Fin m → Vec5 d`—**even when linearly dependent or congested**—
there exists a canonical projective direction `h ∈ canonDirs d` orthogonal to all `m` directions
(`∀ s : Fin m, dot5 (p s) h = 0`). -/
theorem exists_canonDir_orth_subspace {d m : ℕ} (p : Fin m → Vec5 d) (hmd : m < d) :
    ∃ h : Vec5 d, h ∈ canonDirs d ∧ ∀ s : Fin m, dot5 (p s) h = 0 := by
  let proj : Vec5 d → (Fin m → ZMod 5) := fun x s => dot5 (p s) x
  have hcard_cod : Fintype.card (Fin m → ZMod 5) = 5 ^ m := by
    rw [Fintype.card_fun, ZMod.card 5, Fintype.card_fin]
  have hcard_lt : Fintype.card (Fin m → ZMod 5) < Fintype.card (Vec5 d) := by
    rw [hcard_cod, card_vec5]
    exact Nat.pow_lt_pow_right (by decide : 1 < 5) hmd
  obtain ⟨x₁, x₂, hxne, hxeq⟩ := Fintype.exists_ne_map_eq_of_card_lt proj hcard_lt
  let v : Vec5 d := x₁ - x₂
  have hv0 : v ≠ 0 := sub_ne_zero.mpr hxne
  obtain ⟨c, h, hh_mem, hvh⟩ := exists_unit_canonDir_of_ne_zero hv0
  refine ⟨h, hh_mem, ?_⟩
  intro s
  have hs : dot5 (p s) x₁ = dot5 (p s) x₂ := congrFun hxeq s
  have hsub : dot5 (p s) v = 0 := by
    dsimp [v]
    rw [dot5_sub_right, hs, sub_self]
  rw [hvh, dot5_comm, dot5_unitScale_left, dot5_comm] at hsub
  exact (mul_eq_zero.mp hsub).resolve_left c.ne_zero

/-- **Exact 5-Point Affine-Line Constancy (`multiDirWave_const_on_affineLine`):**
Along any kernel vector `h` orthogonal to `p 0, ..., p (m - 1)`, the multi-direction incidence wave
`y ↦ u_base + ∑ s, g s (dot5 (p s) y)` is identically constant across every 5-point affine line
`{x + t • h : t ∈ ZMod 5}` over any `[AddCommGroup R]`. -/
theorem multiDirWave_const_on_affineLine {R : Type*} [AddCommGroup R]
    {d m : ℕ} (p : Fin m → Vec5 d) (u_base : R) (g : Fin m → ZMod 5 → R)
    (h : Vec5 d) (horth : ∀ s : Fin m, dot5 (p s) h = 0)
    (x : Vec5 d) (t : ZMod 5) :
    u_base + (∑ s : Fin m, g s (dot5 (p s) (x + t • h))) =
      u_base + (∑ s : Fin m, g s (dot5 (p s) x)) := by
  congr 1
  apply Finset.sum_congr rfl
  intro s _
  rw [dot5_add_smul_right, horth s, mul_zero, add_zero]

/-- **Dependent-Subspace 5-Point Affine-Line Outlier Denoising (`affineLine_five_point_mode_denoises_exact`):**
For ANY `m < d` active directions `p : Fin m → Vec5 d` (requiring **zero linear-independence hypothesis**,
covering linearly dependent and slice-congested subspaces), baseline `u_base : R`, profiles `g`, and
outlier perturbation `E : Vec5 d → R` (of **arbitrary** magnitudes), there exists a canonical projective
kernel direction `h ∈ canonDirs d` such that at every coordinate `x : Vec5 d` whose 5-point affine line
`{x + t • h : t ∈ ZMod 5}` contains at most `2` nonzero outliers, the true outlier-free wave value
`w x = u_base + ∑ s, g s (dot5 (p s) x)` is the unique strict 5-point mode of the observed line
`t ↦ w (x + t • h) + E (x + t • h)`, recovering `w x` with zero error (which Theorem 3.2 then inverts). -/
theorem affineLine_five_point_mode_denoises_exact {R : Type*} [AddCommGroup R] [DecidableEq R]
    {d m : ℕ} (p : Fin m → Vec5 d) (hmd : m < d)
    (u_base : R) (g : Fin m → ZMod 5 → R) (E : Vec5 d → R) :
    let w : Vec5 d → R := fun y => u_base + ∑ s : Fin m, g s (dot5 (p s) y)
    ∃ h : Vec5 d, h ∈ canonDirs d ∧ (∀ s : Fin m, dot5 (p s) h = 0) ∧
      ∀ x : Vec5 d,
        (((Finset.univ : Finset (ZMod 5)).filter (fun t => E (x + t • h) ≠ 0)).card ≤ 2) →
        IsStrictModeOn (Finset.univ : Finset (ZMod 5))
          (fun t : ZMod 5 => w (x + t • h) + E (x + t • h)) (w x) ∧
        (∀ m_line : R,
          IsStrictModeOn (Finset.univ : Finset (ZMod 5))
            (fun t : ZMod 5 => w (x + t • h) + E (x + t • h)) m_line →
          m_line = w x) := by
  dsimp only
  let w : Vec5 d → R := fun y => u_base + ∑ s : Fin m, g s (dot5 (p s) y)
  obtain ⟨h, hh_mem, horth⟩ := exists_canonDir_orth_subspace p hmd
  refine ⟨h, hh_mem, horth, ?_⟩
  intro x hsupp
  have hmarg0 : ∀ v : R, v ≠ 0 →
      ((Finset.univ : Finset (ZMod 5)).filter (fun _ => (0 : R) = v)).card + 2 * 2 <
        ((Finset.univ : Finset (ZMod 5)).filter (fun _ => (0 : R) = 0)).card := by
    intro v hv
    have hne : (0 : R) ≠ v := Ne.symm hv
    have hc0 : ((Finset.univ : Finset (ZMod 5)).filter (fun _ => (0 : R) = v)).card = 0 := by
      simp [hne]
    have hc5 : ((Finset.univ : Finset (ZMod 5)).filter (fun _ => (0 : R) = 0)).card = 5 := by
      simp [ZMod.card 5]
    omega
  have hpert := mode_unique_under_bounded_support_perturbation
    (Finset.univ : Finset (ZMod 5)) (fun _ : ZMod 5 => (0 : R)) (fun t : ZMod 5 => E (x + t • h))
    0 (w x) 2 hmarg0 hsupp
  have hmode : IsStrictModeOn (Finset.univ : Finset (ZMod 5))
      (fun t : ZMod 5 => w (x + t • h) + E (x + t • h)) (w x) := by
    intro val hval
    have hfeq : ∀ z : R,
        (Finset.univ : Finset (ZMod 5)).filter (fun t => w (x + t • h) + E (x + t • h) = z) =
        (Finset.univ : Finset (ZMod 5)).filter (fun t => w x + (0 : R) + E (x + t • h) = z) := by
      intro z
      apply Finset.filter_congr
      intro t _
      have hconst : w (x + t • h) = w x :=
        multiDirWave_const_on_affineLine p u_base g h horth x t
      rw [hconst, add_zero]
    have hw0 : w x + (0 : R) = w x := add_zero (w x)
    have hpert' := hpert val (by simpa [hw0] using hval)
    rw [hw0] at hpert'
    rw [hfeq val, hfeq (w x)]
    simpa [hw0] using hpert'
  refine ⟨hmode, ?_⟩
  intro m_line hml
  exact hml.unique hmode

/-! ## Part 6: Boyer–Moore Pair-Cancellation Majority, Reference-Row Offset Recovery, 4-Term Transpose & Projective `4 × 4` Contrast -/

/-- Single streaming step of Boyer–Moore pair-cancellation majority voting on `(cand, votes)`. -/
def boyerMooreStep {α : Type*} [DecidableEq α] (st : α × ℕ) (y : α) : α × ℕ :=
  if st.2 = 0 then (y, 1)
  else if y = st.1 then (st.1, st.2 + 1)
  else (st.1, st.2 - 1)

/-- One-pass Boyer–Moore pair-cancellation majority candidate over `l : List α`. -/
def boyerMooreCandidate {α : Type*} [DecidableEq α] (default : α) (l : List α) : α :=
  (l.foldl boyerMooreStep (default, 0)).1

private def bmInv {α : Type*} [DecidableEq α] (x : α) (st : α × ℕ) (l : List α) : Prop :=
  if st.1 = x then l.length < 2 * l.count x + st.2 else l.length + st.2 < 2 * l.count x

private theorem bmInv_step {α : Type*} [DecidableEq α] (x : α) (st : α × ℕ)
    (y : α) (ys : List α) (h : bmInv x st (y :: ys)) :
    bmInv x (boyerMooreStep st y) ys := by
  rcases st with ⟨c, v⟩
  unfold bmInv at h
  unfold bmInv boyerMooreStep
  dsimp only at h ⊢
  by_cases hv0 : v = 0
  · subst hv0
    simp only [↓reduceIte] at h ⊢
    by_cases hyx : y = x
    · subst hyx
      by_cases hcy : c = y <;>
        simp only [hcy, ↓reduceIte, List.length_cons, List.count_cons, beq_self_eq_true] at h ⊢ <;>
        omega
    · by_cases hcx : c = x <;>
        simp only [hcx, hyx, ↓reduceIte, List.length_cons, List.count_cons,
          beq_eq_false_iff_ne.mpr hyx, Bool.false_eq_true] at h ⊢ <;>
        omega
  · simp only [hv0, ↓reduceIte]
    by_cases hyc : y = c
    · subst hyc
      simp only [↓reduceIte]
      by_cases hyx : y = x
      · subst hyx
        simp only [↓reduceIte, List.length_cons, List.count_cons, beq_self_eq_true] at h ⊢
        omega
      · simp only [hyx, ↓reduceIte, List.length_cons, List.count_cons,
          beq_eq_false_iff_ne.mpr hyx, Bool.false_eq_true] at h ⊢
        omega
    · simp only [hyc, ↓reduceIte]
      by_cases hcx : c = x
      · subst hcx
        simp only [↓reduceIte, List.length_cons, List.count_cons,
          beq_eq_false_iff_ne.mpr hyc, Bool.false_eq_true] at h ⊢
        omega
      · simp only [hcx, ↓reduceIte] at h ⊢
        by_cases hyx : y = x
        · subst hyx
          simp only [↓reduceIte, List.length_cons, List.count_cons, beq_self_eq_true] at h
          omega
        · simp only [↓reduceIte, List.length_cons, List.count_cons,
            beq_eq_false_iff_ne.mpr hyx, Bool.false_eq_true] at h
          omega

private theorem bmInv_foldl {α : Type*} [DecidableEq α] (x : α) :
    ∀ (l : List α) (st : α × ℕ), bmInv x st l → bmInv x (l.foldl boyerMooreStep st) []
  | [], _, h => h
  | y :: ys, st, h => bmInv_foldl x ys (boyerMooreStep st y) (bmInv_step x st y ys h)

/-- **One-Pass Boyer–Moore Strict Majority Recovery (`boyerMoore_recovers_strict_majority`):**
Whenever an element `x : α` appears strictly more than `l.length / 2` times (`2 * l.count x > l.length`),
one-pass pair cancellation `boyerMooreCandidate default l` returns `x` exactly. -/
theorem boyerMoore_recovers_strict_majority {α : Type*} [DecidableEq α]
    (default x : α) (l : List α) (hmaj : 2 * l.count x > l.length) :
    boyerMooreCandidate default l = x := by
  have h0 : bmInv x (default, 0) l := by
    unfold bmInv
    by_cases hd : default = x <;> simp [hd, gt_iff_lt.mp hmaj]
  have hend := bmInv_foldl x l (default, 0) h0
  unfold boyerMooreCandidate
  unfold bmInv at hend
  by_cases hres : (l.foldl boyerMooreStep (default, 0)).1 = x
  · exact hres
  · simp only [hres, ↓reduceIte, List.length_nil, List.count_nil] at hend
    omega

private theorem count_ofFn_eq_card_filter {α : Type*} [DecidableEq α] :
    ∀ {n : ℕ} (f : Fin n → α) (a : α),
      (List.ofFn f).count a = ((Finset.univ : Finset (Fin n)).filter (fun j => f j = a)).card
  | 0, _, _ => by simp
  | n + 1, f, a => by
    rw [List.ofFn_succ, List.count_cons, count_ofFn_eq_card_filter (fun i : Fin n => f i.succ) a]
    rw [Finset.card_filter, Finset.card_filter, Fin.sum_univ_succ]
    by_cases h0 : f 0 = a
    · subst h0
      simp only [beq_self_eq_true, ↓reduceIte]
      omega
    · simp only [beq_eq_false_iff_ne.mpr h0, Bool.false_eq_true, ↓reduceIte, h0]
      omega

/-- **Reference-Row Boyer–Moore Additive Offset Recovery (`refRow_boyerMoore_recovers_row_offset_exact`):**
Over any `[AddCommGroup R]`, subtracting a reference row `j ↦ u_r + v j + E_r j` from row
`j ↦ u_i + v j + E_i j` cancels arbitrary column offsets `v j` identically; if fewer than `n / 2`
columns are corrupted in either row (`2 * #{j | E_i j ≠ 0 ∨ E_r j ≠ 0} < n`), one-pass Boyer–Moore
recovers `u_i - u_r` with zero error regardless of outlier magnitudes. -/
theorem refRow_boyerMoore_recovers_row_offset_exact {R : Type*} [AddCommGroup R] [DecidableEq R]
    {n : ℕ} (u_i u_r : R) (v E_i E_r : Fin n → R)
    (hcorr : 2 * ((Finset.univ : Finset (Fin n)).filter (fun j => E_i j ≠ 0 ∨ E_r j ≠ 0)).card < n) :
    boyerMooreCandidate 0
      (List.ofFn (fun j : Fin n => (u_i + v j + E_i j) - (u_r + v j + E_r j))) = u_i - u_r := by
  let diff : Fin n → R := fun j => (u_i + v j + E_i j) - (u_r + v j + E_r j)
  let bad : Finset (Fin n) := (Finset.univ : Finset (Fin n)).filter (fun j => E_i j ≠ 0 ∨ E_r j ≠ 0)
  let good : Finset (Fin n) := (Finset.univ : Finset (Fin n)).filter (fun j => diff j = u_i - u_r)
  have hbad_lt : 2 * bad.card < n := hcorr
  have hcover : (Finset.univ : Finset (Fin n)) ⊆ good ∪ bad := by
    intro j _
    rw [Finset.mem_union]
    by_cases hb : E_i j ≠ 0 ∨ E_r j ≠ 0
    · exact Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hb⟩)
    · push_neg at hb
      refine Or.inl (Finset.mem_filter.mpr ⟨Finset.mem_univ j, ?_⟩)
      dsimp [diff]
      rw [hb.1, hb.2]
      abel
  have hcard_univ : n ≤ good.card + bad.card := by
    calc n = (Finset.univ : Finset (Fin n)).card := by simp
      _ ≤ (good ∪ bad).card := Finset.card_le_card hcover
      _ ≤ good.card + bad.card := Finset.card_union_le good bad
  apply boyerMoore_recovers_strict_majority
  rw [List.length_ofFn, count_ofFn_eq_card_filter]
  change 2 * good.card > n
  omega

/-- **Exact Four-Term Hybrid Adjoint / Transpose Product (`four_term_hybrid_transpose_exact`):**
Over any `CommRing R`, if `A = u 1^T + 1 v^T + C * R_mat + E`, then the adjoint product
`(A^T * G)_{j, k}` decomposes into `v_j * (∑_i G_{i, k})`, `∑_i u_i * G_{i, k}`, the factored
incidence adjoint `(R_mat^T * (C^T * G))_{j, k}`, and the sparse residual adjoint `(E^T * G)_{j, k}`. -/
theorem four_term_hybrid_transpose_exact {R I K : Type*} [CommRing R]
    [Fintype I] [DecidableEq I] [Fintype K] [DecidableEq K]
    {m n : ℕ}
    (A : Matrix (Fin m) I R) (G : Matrix (Fin m) (Fin n) R)
    (u : Fin m → R) (v : I → R)
    (C : Matrix (Fin m) K R) (R_mat : Matrix K I R) (E : Matrix (Fin m) I R)
    (hA : A = Matrix.of (fun i j => u i + v j) + C * R_mat + E)
    (j : I) (k : Fin n) :
    (A.transpose * G) j k =
      v j * (∑ i : Fin m, G i k) +
      (∑ i : Fin m, u i * G i k) +
      (R_mat.transpose * (C.transpose * G)) j k +
      (E.transpose * G) j k := by
  subst hA
  simp only [Matrix.transpose_add, Matrix.transpose_mul, Matrix.add_mul,
    Matrix.mul_assoc, Matrix.add_apply]
  congr 2
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply,
    add_mul, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- **Projective `4 × 4` Line Contrast Identity (`projective_line_4x4_contrast_exact`):**
Over every `CommRing R`, for any field `f : Vec5 d → R`, row gain profile `h : ZMod 5 → R`,
direction `a : Vec5 d`, and nonzero scalar unit `c : (ZMod 5)ˣ`, subtracting the zero-residue
baseline `h 0 * totalSum f` reduces the directional correlation along `c • a` to the 4-term
nonzero-residue contrast sum `∑_{t ∈ {1, 2, 3, 4}} (h (c * t) - h 0) * sliceSum f a t`. -/
theorem projective_line_4x4_contrast_exact {R : Type*} [CommRing R] {d : ℕ}
    (f : Vec5 d → R) (h : ZMod 5 → R) (a : Vec5 d) (c : (ZMod 5)ˣ) :
    (∑ x : Vec5 d, h (dot5 (unitScale c a) x) * f x) - h 0 * totalSum f =
      ∑ t ∈ ({1, 2, 3, 4} : Finset (ZMod 5)), (h (c.val * t) - h 0) * sliceSum f a t := by
  have hpart_weighted :
      (∑ x : Vec5 d, h (dot5 (unitScale c a) x) * f x) =
      ∑ t : ZMod 5, h (c.val * t) * sliceSum f a t := by
    rw [← Finset.sum_fiberwise_of_maps_to (fun x (_ : x ∈ (Finset.univ : Finset (Vec5 d))) =>
      Finset.mem_univ (dot5 a x))]
    apply Finset.sum_congr rfl
    intro t _
    unfold sliceSum
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro x hx
    have hxt : dot5 a x = t := (Finset.mem_filter.mp hx).2
    rw [dot5_unitScale_left, hxt]
  have hpart_total :
      totalSum f = ∑ t : ZMod 5, sliceSum f a t := by
    unfold totalSum sliceSum
    rw [← Finset.sum_fiberwise_of_maps_to (fun x (_ : x ∈ (Finset.univ : Finset (Vec5 d))) =>
      Finset.mem_univ (dot5 a x))]
  rw [hpart_weighted, hpart_total, Finset.mul_sum, ← Finset.sum_sub_distrib]
  have hsub_term :
      (∑ t : ZMod 5, (h (c.val * t) * sliceSum f a t - h 0 * sliceSum f a t)) =
      ∑ t : ZMod 5, (h (c.val * t) - h 0) * sliceSum f a t := by
    apply Finset.sum_congr rfl
    intro t _
    ring
  rw [hsub_term]
  have huniv5 :
      (Finset.univ : Finset (ZMod 5)) = insert (0 : ZMod 5) ({1, 2, 3, 4} : Finset (ZMod 5)) := by
    decide
  have h0not : (0 : ZMod 5) ∉ ({1, 2, 3, 4} : Finset (ZMod 5)) := by
    decide
  rw [huniv5, Finset.sum_insert h0not]
  simp

/-! ## Part 7: Blind Shuffled 2-Adic Valuation Extraction, Coordinate Identification & Determinant Factorization -/

/-- **2-Adic Valuation Exponent & Odd-Gain Uniqueness (`odd_mul_two_pow_inj`):**
For arbitrary odd integers `g₁, g₂ : ℤ` (`¬ (2 ∣ g₁)`, `¬ (2 ∣ g₂)`) and exponents `t₁, t₂ : ℕ`,
`g₁ * 2^t₁ = g₂ * 2^t₂` implies `t₁ = t₂ ∧ g₁ = g₂`, proving that trailing-zero 2-adic valuation
uniquely extracts `<p_i, q_j> ∈ {0, 1, 2, 3, 4}` invariant to arbitrary signed odd row/column gains. -/
theorem odd_mul_two_pow_inj {g₁ g₂ : ℤ} {t₁ t₂ : ℕ}
    (hg₁ : ¬ ((2 : ℤ) ∣ g₁)) (hg₂ : ¬ ((2 : ℤ) ∣ g₂))
    (heq : g₁ * (2 : ℤ) ^ t₁ = g₂ * (2 : ℤ) ^ t₂) :
    t₁ = t₂ ∧ g₁ = g₂ := by
  rcases lt_trichotomy t₁ t₂ with hlt | hsame | hgt
  · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_lt hlt
    have hpow : (2 : ℤ) ^ t₂ = (2 * (2 : ℤ) ^ d) * (2 : ℤ) ^ t₁ := by
      rw [hd]; ring
    rw [hpow, ← mul_assoc] at heq
    have hne : (2 : ℤ) ^ t₁ ≠ 0 := pow_ne_zero t₁ (by decide)
    have hg1_eq : g₁ = 2 * (g₂ * (2 : ℤ) ^ d) := by
      have hcancel := mul_right_cancel₀ hne heq
      linarith
    exact False.elim (hg₁ ⟨g₂ * (2 : ℤ) ^ d, hg1_eq⟩)
  · subst hsame
    have hne : (2 : ℤ) ^ t₁ ≠ 0 := pow_ne_zero t₁ (by decide)
    exact ⟨rfl, mul_right_cancel₀ hne heq⟩
  · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_lt hgt
    have hpow : (2 : ℤ) ^ t₁ = (2 * (2 : ℤ) ^ d) * (2 : ℤ) ^ t₂ := by
      rw [hd]; ring
    rw [hpow, ← mul_assoc] at heq
    have hne : (2 : ℤ) ^ t₂ ≠ 0 := pow_ne_zero t₂ (by decide)
    have hg2_eq : g₂ = 2 * (g₁ * (2 : ℤ) ^ d) := by
      have hcancel := mul_right_cancel₀ hne heq.symm
      linarith
    exact False.elim (hg₂ ⟨g₁ * (2 : ℤ) ^ d, hg2_eq⟩)

/-- Standard coordinate unit-basis vector `e_{axis} : Vec5 d` over `ZMod 5`. -/
def stdBasis5 {d : ℕ} (axis : Fin d) : Vec5 d :=
  fun k => if k = axis then 1 else 0

/-- **Hidden-Shuffled `F_5^d` Unit-Basis Coordinate Identification (`f5_basis_pairing_identifies_coord`):**
Any two vectors `p, p' : Vec5 d` having equal `ZMod 5` dot pairings against the `d` standard unit-basis
columns `stdBasis5 0, ..., stdBasis5 (d - 1)` satisfy `p = p'`. -/
theorem f5_basis_pairing_identifies_coord {d : ℕ} (p p' : Vec5 d)
    (h : ∀ axis : Fin d, dot5 p (stdBasis5 axis) = dot5 p' (stdBasis5 axis)) :
    p = p' := by
  funext axis
  have hax := h axis
  simpa [dot5, stdBasis5] using hax

/-- **Shuffled & Column-Scaled Determinant Factorization (`det_reindex_mul_colScale_exact`):**
Over every `CommRing R`, under arbitrary row/column permutations `π_r, π_c : Equiv.Perm (Fin N)`
and column gains `v : Fin N → R`, the determinant of `A_{i, j} = v_j * M_{π_r(i), π_c(j)}` factors
exactly into `sign(π_r) * sign(π_c) * (∏_j v_j) * det(M)`. -/
theorem det_reindex_mul_colScale_exact {R : Type*} [CommRing R] {N : ℕ}
    (M : Matrix (Fin N) (Fin N) R)
    (π_r π_c : Equiv.Perm (Fin N))
    (v : Fin N → R) :
    Matrix.det (Matrix.of fun i j => v j * M (π_r i) (π_c j)) =
      ((Equiv.Perm.sign π_r : ℤ) : R) * ((Equiv.Perm.sign π_c : ℤ) : R) *
        (∏ j : Fin N, v j) * Matrix.det M := by
  have hscale :
      Matrix.det (Matrix.of fun i j => v j * M (π_r i) (π_c j)) =
        (∏ j : Fin N, v j) * Matrix.det (M.submatrix π_r π_c) := by
    simpa [Matrix.submatrix] using Matrix.det_mul_row v (M.submatrix π_r π_c)
  have hsub_split : M.submatrix π_r π_c = (M.submatrix id π_c).submatrix π_r id := rfl
  have hrow_perm :
      Matrix.det ((M.submatrix id π_c).submatrix π_r id) =
        ((Equiv.Perm.sign π_r : ℤ) : R) * Matrix.det (M.submatrix id π_c) :=
    Matrix.det_permute π_r (M.submatrix id π_c)
  have hcol_tr : M.submatrix id π_c = (M.transpose.submatrix π_c id).transpose := rfl
  have hcol_perm :
      Matrix.det (M.submatrix id π_c) =
        ((Equiv.Perm.sign π_c : ℤ) : R) * Matrix.det M := by
    rw [hcol_tr, Matrix.det_transpose, Matrix.det_permute π_c M.transpose, Matrix.det_transpose]
  rw [hscale, hsub_split, hrow_perm, hcol_perm]
  ring

/-- **Block-Diagonal Projective-Line Determinant Product (`det_blockDiag_fin_prod`):**
Over every `CommRing R`, the determinant of the `L`-line `4 × 4` block-diagonal contrast
matrix `Matrix.blockDiagonal D` equals `∏ p : Fin L, (D p).det`. -/
theorem det_blockDiag_fin_prod {R : Type*} [CommRing R] {L : ℕ}
    (D : Fin L → Matrix (Fin 4) (Fin 4) R) :
    (Matrix.blockDiagonal D).det = ∏ p : Fin L, (D p).det :=
  Matrix.det_blockDiagonal D

/-- **Origin-Plus-Contrast Block-Triangular Determinant Factorization
(`det_origin_plus_blockTriangular_exact`):**
Over every `CommRing R`, for any `1 × 1` origin total scalar `h00 : R`, lower-left origin
column `L_orig : Matrix I (Fin 1) R`, and contrast block `D : Matrix I I R`, the block
lower-triangular matrix `Matrix.fromBlocks !![h00] 0 L_orig D` has determinant `h00 * D.det`. -/
theorem det_origin_plus_blockTriangular_exact {R I : Type*} [CommRing R]
    [Fintype I] [DecidableEq I]
    (h00 : R) (L_orig : Matrix I (Fin 1) R) (D : Matrix I I R) :
    (Matrix.fromBlocks (Matrix.of ![![h00]]) 0 L_orig D).det = h00 * D.det := by
  rw [Matrix.det_fromBlocks_zero₁₂, Matrix.det_fin_one]
  rfl

/-- **Complete Shuffled Total-Plus-Contrast Determinant Factorization
(`det_total_plus_contrast_factorization_exact`):**
Over every `CommRing R`, if a permuted and column-scaled `N × N` matrix `A` factors through an
index chart `e : Fin N ≃ Fin 1 ⊕ (Fin 4 × Fin L)` into the origin-plus-contrast lower-triangular
block matrix `M_chart = Matrix.fromBlocks !![h00] 0 L_orig (Matrix.blockDiagonal D)` times the
incidence chart matrix `R_chart`, then
`A.det = sign(π_r) * sign(π_c) * (∏ j, v j) * h00 * (∏ p, (D p).det) * R_chart.det`. -/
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
        (∏ j : Fin N, v j) * h00 * (∏ p : Fin L, (D p).det) * R_chart.det := by
  let M_chart := Matrix.fromBlocks (Matrix.of ![![h00]]) 0 L_orig (Matrix.blockDiagonal D)
  let M : Matrix (Fin N) (Fin N) R := Matrix.reindex e.symm e.symm (M_chart * R_chart)
  have hA_eq : A = Matrix.of (fun i j => v j * M (π_r i) (π_c j)) := by
    rw [hA]
    ext i j
    simp [M, M_chart]
  have hM_det : M.det = h00 * (∏ p : Fin L, (D p).det) * R_chart.det := by
    change (Matrix.reindex e.symm e.symm (M_chart * R_chart)).det = _
    rw [Matrix.det_reindex_self, Matrix.det_mul,
      det_origin_plus_blockTriangular_exact, det_blockDiag_fin_prod]
  rw [hA_eq, det_reindex_mul_colScale_exact M π_r π_c v, hM_det]
  ring

private theorem gram4_scaled_det_comm {S : Type*} [CommRing S] (x : S) :
    (Matrix.of (fun i j : Fin 4 => if i = j then 4 * x else -x)).det = 125 * x ^ 4 := by
  let B_int : Matrix (Fin 4) (Fin 4) ℤ :=
    Matrix.of (fun i j : Fin 4 => if i = j then 4 else -1)
  have hB_det : B_int.det = 125 := by decide
  have hscale :
      Matrix.of (fun i j : Fin 4 => if i = j then 4 * x else -x) =
        x • ((Int.castRingHom S).mapMatrix B_int) := by
    ext i j
    by_cases hij : i = j <;> simp [B_int, hij] <;> ring
  rw [hscale, Matrix.det_smul, Fintype.card_fin, ← RingHom.map_det, hB_det]
  simp
  ring

/-- **Centered `4 × 4` Hyperplane-Slice Gram Block Determinant (`gram4_slice_block_det_exact`):**
1. Over every `CommRing R`, the cleared-denominator `4 × 4` centered slice Gram matrix
   `B(m) = m (5 I_4 - J_4)` (`4 * m` on the diagonal, `-m` off the diagonal) has exact
   determinant `125 * m^4`.
2. Over `ℚ`, the centered `4 × 4` slice Gram block `q (I_4 - (1/5) J_4)` (where `q = N / 5 = 5^(d-1)`)
   has exact determinant `q^4 / 5`. -/
theorem gram4_slice_block_det_exact {R : Type*} [CommRing R] (m : R) (q : ℚ) :
    (Matrix.of (fun i j : Fin 4 => if i = j then 4 * m else -m)).det = 125 * m ^ 4 ∧
    (Matrix.of (fun i j : Fin 4 =>
      q * ((if i = j then (1 : ℚ) else 0) - (1 / 5 : ℚ)))).det = q ^ 4 / 5 := by
  refine ⟨gram4_scaled_det_comm m, ?_⟩
  have hrat :
      Matrix.of (fun i j : Fin 4 => q * ((if i = j then (1 : ℚ) else 0) - (1 / 5 : ℚ))) =
      Matrix.of (fun i j : Fin 4 => if i = j then 4 * (q / 5) else -(q / 5)) := by
    ext i j
    by_cases hij : i = j <;> simp [hij] <;> ring
  rw [hrat, gram4_scaled_det_comm (q / 5)]
  ring

/-! ## Part 8: Exact Non-Vanishing `[Invertible (5 : R)]` Hyperplane-Incidence Reconstruction -/

/-- **Exact Non-Vanishing Hyperplane-Incidence Pointwise Reconstruction
(`invertible5_incidence_reconstruction_exact`):**
Over every commutative ring `R` in which `5` is invertible (`[Invertible (5 : R)]`, including `ℚ`,
`ℝ`, `ℂ`, `ℤ[1/5]`, and every finite field `𝔽_q` of characteristic `≠ 5`), for every dimension
`d ≥ 1` and every function `f : Vec5 d → R`, scaling the centered hyperplane backprojection
`pooled f y - (mu5 d : R) * totalSum f` by `(⅟(5 : R)) ^ (d - 1)` recovers `f y` identically at
every coordinate `y : Vec5 d` without scalar vanishing, and expresses `f` explicitly as a
linear combination of canonical-direction hyperplane indicators and the global baseline `totalSum f`. -/
theorem invertible5_incidence_reconstruction_exact {R : Type*} [CommRing R] [Invertible (5 : R)]
    {d : ℕ} (hd : 1 ≤ d) (f : Vec5 d → R) (y : Vec5 d) :
    (⅟(5 : R)) ^ (d - 1) * (pooled f y - (mu5 d : R) * totalSum f) = f y ∧
    f y =
      -(⅟(5 : R)) ^ (d - 1) * (mu5 d : R) * totalSum f +
        ∑ p ∈ canonDirs d, (⅟(5 : R)) ^ (d - 1) * sliceSum f p (dot5 p y) := by
  have hinv_base := incidence_inversion_exact hd f y
  have hcast : ((5 ^ (d - 1) : ℕ) : R) = (5 : R) ^ (d - 1) := by push_cast; rfl
  have hcancel : (⅟(5 : R)) ^ (d - 1) * (5 : R) ^ (d - 1) = 1 := by
    rw [← mul_pow, invOf_mul_self, one_pow]
  have hrec : (⅟(5 : R)) ^ (d - 1) * (pooled f y - (mu5 d : R) * totalSum f) = f y := by
    rw [hinv_base, hcast, ← mul_assoc, hcancel, one_mul]
  refine ⟨hrec, ?_⟩
  rw [← hrec]
  unfold pooled
  rw [mul_sub, Finset.mul_sum]
  ring

/-! ## Part 9: Universal Multi-Layer Straight-Line `[AddCommGroup R]` and `[CommRing R]` Circuits -/

/-- Elementary gate over wire set `W` in the pure `[AddCommGroup R]` signature (contains NO
multiplication or ring constants): wire fan-out `copy`, additive identity `zero`, unary negation
`neg`, binary addition `add`, and binary subtraction `sub`. -/
inductive AddOp (W : Type) where
  | copy (w : W)
  | zero
  | neg (w : W)
  | add (w₁ w₂ : W)
  | sub (w₁ w₂ : W)

namespace AddOp

def eval {R : Type*} [AddCommGroup R] {W : Type} (env : W → R) : AddOp W → R
  | .copy w => env w
  | .zero => 0
  | .neg w => -(env w)
  | .add w₁ w₂ => env w₁ + env w₂
  | .sub w₁ w₂ => env w₁ - env w₂

/-- Counts binary group additions and subtractions (`.add` and `.sub`). -/
def isAdd {W : Type} : AddOp W → Bool
  | .add _ _ => true
  | .sub _ _ => true
  | _ => false

/-- Counts unary sign negations (`.neg`). -/
def isNeg {W : Type} : AddOp W → Bool
  | .neg _ => true
  | _ => false

def mapWire {W₁ W₂ : Type} (f : W₁ → W₂) : AddOp W₁ → AddOp W₂
  | .copy w => .copy (f w)
  | .zero => .zero
  | .neg w => .neg (f w)
  | .add w₁ w₂ => .add (f w₁) (f w₂)
  | .sub w₁ w₂ => .sub (f w₁) (f w₂)

@[simp] theorem eval_mapWire {R : Type*} [AddCommGroup R] {W₁ W₂ : Type}
    (f : W₁ → W₂) (op : AddOp W₁) (env : W₂ → R) :
    (op.mapWire f).eval env = op.eval (fun w => env (f w)) := by
  cases op <;> rfl

@[simp] theorem isAdd_mapWire {W₁ W₂ : Type} (f : W₁ → W₂) (op : AddOp W₁) :
    (op.mapWire f).isAdd = op.isAdd := by
  cases op <;> rfl

@[simp] theorem isNeg_mapWire {W₁ W₂ : Type} (f : W₁ → W₂) (op : AddOp W₁) :
    (op.mapWire f).isNeg = op.isNeg := by
  cases op <;> rfl

end AddOp

/-- Universal multi-layer straight-line addition-only circuit from wire type `W₁` to `W₂`.
Every non-identity step computes a complete finite wire layer `W₂` (`inst : Fintype W₂`), allowing
arbitrary fan-out sharing of computed wires to downstream layers while charging `+1` in
`AddCircuit.adds` for each binary `.add`/`.sub` gate in `W₂` and `+1` in `AddCircuit.negs` for
each unary `.neg` gate in `W₂`. -/
inductive AddCircuit : Type → Type → Type 1 where
  | id (W : Type) : AddCircuit W W
  | step {W₁ W₂ W₃ : Type} (inst : Fintype W₂)
      (layer : W₂ → AddOp W₁) (rest : AddCircuit W₂ W₃) : AddCircuit W₁ W₃

namespace AddCircuit

def eval {R : Type*} [AddCommGroup R] :
    {W₁ W₂ : Type} → AddCircuit W₁ W₂ → (W₁ → R) → (W₂ → R)
  | _, _, .id _, env => env
  | _, _, .step _ layer rest, env => rest.eval (fun w₂ => (layer w₂).eval env)

def adds : {W₁ W₂ : Type} → AddCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0
  | _, _, .step inst layer rest =>
    ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isAdd = true)).card + rest.adds

def negs : {W₁ W₂ : Type} → AddCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0
  | _, _, .step inst layer rest =>
    ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isNeg = true)).card + rest.negs

/-- Sequential composition of two `AddCircuit`s. -/
def comp : {W₁ W₂ W₃ : Type} → AddCircuit W₁ W₂ → AddCircuit W₂ W₃ → AddCircuit W₁ W₃
  | _, _, _, .id _, c₂ => c₂
  | _, _, _, .step inst layer rest, c₂ => .step inst layer (rest.comp c₂)

@[simp] theorem eval_comp {R : Type*} [AddCommGroup R] {W₁ W₂ W₃ : Type}
    (c₁ : AddCircuit W₁ W₂) (c₂ : AddCircuit W₂ W₃) (env : W₁ → R) :
    (c₁.comp c₂).eval env = c₂.eval (c₁.eval env) := by
  induction c₁ with
  | id _ => rfl
  | step _ layer rest ih => simp [comp, eval, ih]

@[simp] theorem adds_comp {W₁ W₂ W₃ : Type}
    (c₁ : AddCircuit W₁ W₂) (c₂ : AddCircuit W₂ W₃) :
    (c₁.comp c₂).adds = c₁.adds + c₂.adds := by
  induction c₁ with
  | id _ => simp [comp, adds]
  | step _ layer rest ih => simp [comp, adds, ih, Nat.add_assoc]

@[simp] theorem negs_comp {W₁ W₂ W₃ : Type}
    (c₁ : AddCircuit W₁ W₂) (c₂ : AddCircuit W₂ W₃) :
    (c₁.comp c₂).negs = c₁.negs + c₂.negs := by
  induction c₁ with
  | id _ => simp [comp, negs]
  | step _ layer rest ih => simp [comp, negs, ih, Nat.add_assoc]

/-- Zero-addition pure wire-routing layer (`w₂ ↦ env (src w₂)`). -/
def copyLayer {W₁ W₂ : Type} [Fintype W₂] (src : W₂ → W₁) : AddCircuit W₁ W₂ :=
  .step inferInstance (fun w₂ => .copy (src w₂)) (.id W₂)

@[simp] theorem eval_copyLayer {R : Type*} [AddCommGroup R] {W₁ W₂ : Type} [Fintype W₂]
    (src : W₂ → W₁) (env : W₁ → R) :
    (copyLayer src).eval env = fun w₂ => env (src w₂) := rfl

@[simp] theorem adds_copyLayer {W₁ W₂ : Type} [Fintype W₂] (src : W₂ → W₁) :
    (copyLayer src).adds = 0 := by
  simp [copyLayer, adds, AddOp.isAdd]

@[simp] theorem negs_copyLayer {W₁ W₂ : Type} [Fintype W₂] (src : W₂ → W₁) :
    (copyLayer src).negs = 0 := by
  simp [copyLayer, negs, AddOp.isNeg]

/-- Replicate an `AddCircuit W₁ W₂` independently in parallel across a finite outer index `O`. -/
def mapOuter (O : Type) [Fintype O] :
    {W₁ W₂ : Type} → AddCircuit W₁ W₂ → AddCircuit (O × W₁) (O × W₂)
  | _, _, .id W => .id (O × W)
  | _, _, .step inst layer rest =>
    .step (@instFintypeProd O _ _ inst)
      (fun ow => (layer ow.2).mapWire (fun w₁ => (ow.1, w₁)))
      (mapOuter O rest)

@[simp] theorem eval_mapOuter {R : Type*} [AddCommGroup R] (O : Type) [Fintype O]
    {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) (env : O × W₁ → R) (ow : O × W₂) :
    (c.mapOuter O).eval env ow = c.eval (fun w₁ => env (ow.1, w₁)) ow.2 := by
  induction c with
  | id _ =>
    rcases ow with ⟨o, w⟩
    rfl
  | step _ layer rest ih =>
    simp only [mapOuter, eval]
    rw [ih]
    congr 1
    funext w₂
    simp [AddOp.eval_mapWire]

@[simp] theorem adds_mapOuter (O : Type) [Fintype O]
    {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) :
    (c.mapOuter O).adds = Fintype.card O * c.adds := by
  induction c with
  | id _ => simp [mapOuter, adds]
  | step inst layer rest ih =>
    simp only [mapOuter, adds, ih, AddOp.isAdd_mapWire]
    have hcard :
        ((@Finset.univ (O × _) (@instFintypeProd O _ _ inst)).filter
          (fun ow => (layer ow.2).isAdd = true)).card =
        Fintype.card O *
          ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isAdd = true)).card := by
      have hprod :
          (@Finset.univ (O × _) (@instFintypeProd O _ _ inst)).filter
            (fun ow => (layer ow.2).isAdd = true) =
          (Finset.univ : Finset O) ×ˢ
            ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isAdd = true)) := by
        ext ⟨o, w₂⟩
        simp [@Finset.mem_univ _ inst, @Finset.mem_univ (O × _) (@instFintypeProd O _ _ inst)]
      rw [hprod, Finset.card_product, Finset.card_univ]
    rw [hcard, Nat.mul_add]

@[simp] theorem negs_mapOuter (O : Type) [Fintype O]
    {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) :
    (c.mapOuter O).negs = Fintype.card O * c.negs := by
  induction c with
  | id _ => simp [mapOuter, negs]
  | step inst layer rest ih =>
    simp only [mapOuter, negs, ih, AddOp.isNeg_mapWire]
    have hcard :
        ((@Finset.univ (O × _) (@instFintypeProd O _ _ inst)).filter
          (fun ow => (layer ow.2).isNeg = true)).card =
        Fintype.card O *
          ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isNeg = true)).card := by
      have hprod :
          (@Finset.univ (O × _) (@instFintypeProd O _ _ inst)).filter
            (fun ow => (layer ow.2).isNeg = true) =
          (Finset.univ : Finset O) ×ˢ
            ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isNeg = true)) := by
        ext ⟨o, w₂⟩
        simp [@Finset.mem_univ _ inst, @Finset.mem_univ (O × _) (@instFintypeProd O _ _ inst)]
      rw [hprod, Finset.card_product, Finset.card_univ]
    rw [hcard, Nat.mul_add]

/-- Multi-output summation gadget over `AddCircuit`: passes through `C_out` wires at `0` additions
and sums `k + 1` input wires `sumSrc s 0 + ... + sumSrc s k` for each `s : S_out` using
`k * Fintype.card S_out` binary `.add` gates and `0` `.neg` gates. -/
def copyAndFinSumCircuit :
    (k : ℕ) → {W_in C_out S_out : Type} → [Fintype C_out] → [Fintype S_out] →
      (C_out → W_in) → (S_out → Fin (k + 1) → W_in) → AddCircuit W_in (C_out ⊕ S_out)
  | 0, _, C_out, S_out, _, _, copySrc, sumSrc =>
    .step inferInstance
      (Sum.elim (fun c => .copy (copySrc c)) (fun s => .copy (sumSrc s 0)))
      (.id (C_out ⊕ S_out))
  | k + 1, _, C_out, S_out, _, _, copySrc, sumSrc =>
    let prev := copyAndFinSumCircuit k
      (C_out := C_out ⊕ S_out) (S_out := S_out)
      (Sum.elim copySrc (fun s => sumSrc s (Fin.last (k + 1))))
      (fun s r => sumSrc s r.castSucc)
    let combine : (C_out ⊕ S_out) → AddOp ((C_out ⊕ S_out) ⊕ S_out) :=
      Sum.elim (fun c => .copy (.inl (.inl c))) (fun s => .add (.inr s) (.inl (.inr s)))
    prev.comp (.step inferInstance combine (.id (C_out ⊕ S_out)))

theorem eval_copyAndFinSumCircuit {R : Type*} [AddCommGroup R]
    (k : ℕ) {W_in C_out S_out : Type} [Fintype C_out] [Fintype S_out]
    (copySrc : C_out → W_in) (sumSrc : S_out → Fin (k + 1) → W_in) (env : W_in → R) :
    (∀ c : C_out, (copyAndFinSumCircuit k copySrc sumSrc).eval env (.inl c) = env (copySrc c)) ∧
    (∀ s : S_out, (copyAndFinSumCircuit k copySrc sumSrc).eval env (.inr s) =
      ∑ r : Fin (k + 1), env (sumSrc s r)) := by
  induction k generalizing C_out with
  | zero =>
    refine ⟨fun _ => rfl, fun s => ?_⟩
    simp [copyAndFinSumCircuit, eval, AddOp.eval]
  | succ k ih =>
    have hprev := ih
      (C_out := C_out ⊕ S_out)
      (Sum.elim copySrc (fun s => sumSrc s (Fin.last (k + 1))))
      (fun s r => sumSrc s r.castSucc)
    refine ⟨fun c => ?_, fun s => ?_⟩
    · simp only [copyAndFinSumCircuit, eval_comp, eval, Sum.elim_inl, AddOp.eval]
      exact hprev.1 (.inl c)
    · simp only [copyAndFinSumCircuit, eval_comp, eval, Sum.elim_inr, AddOp.eval]
      rw [hprev.2 s, hprev.1 (.inr s), Sum.elim_inr]
      exact (Fin.sum_univ_castSucc (fun r => env (sumSrc s r))).symm

theorem adds_copyAndFinSumCircuit
    (k : ℕ) {W_in C_out S_out : Type} [Fintype C_out] [Fintype S_out]
    (copySrc : C_out → W_in) (sumSrc : S_out → Fin (k + 1) → W_in) :
    (copyAndFinSumCircuit k copySrc sumSrc).adds = k * Fintype.card S_out := by
  induction k generalizing C_out with
  | zero =>
    have hempty :
        ((Finset.univ : Finset (C_out ⊕ S_out)).filter
          (fun cs =>
            (Sum.elim (fun c => AddOp.copy (copySrc c))
              (fun s => AddOp.copy (sumSrc s 0)) cs).isAdd = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro (c | s) _ <;> exact Bool.false_ne_true
    simp [copyAndFinSumCircuit, adds, hempty]
  | succ k ih =>
    simp only [copyAndFinSumCircuit, adds_comp, ih, adds, Nat.add_zero]
    have hcard :
        ((Finset.univ : Finset (C_out ⊕ S_out)).filter
          (fun cs =>
            (Sum.elim (fun c => AddOp.copy (Sum.inl (Sum.inl c)))
              (fun s => AddOp.add (Sum.inr s) (Sum.inl (Sum.inr s))) cs :
                AddOp ((C_out ⊕ S_out) ⊕ S_out)).isAdd = true)).card =
        Fintype.card S_out := by
      have hmap :
          ((Finset.univ : Finset (C_out ⊕ S_out)).filter
            (fun cs =>
              (Sum.elim (fun c => AddOp.copy (Sum.inl (Sum.inl c)))
                (fun s => AddOp.add (Sum.inr s) (Sum.inl (Sum.inr s))) cs :
                  AddOp ((C_out ⊕ S_out) ⊕ S_out)).isAdd = true)) =
          (Finset.univ : Finset S_out).map ⟨Sum.inr, Sum.inr_injective⟩ := by
        ext cs
        rw [Finset.mem_filter, Finset.mem_map]
        cases cs <;> simp [AddOp.isAdd]
      rw [hmap, Finset.card_map, Finset.card_univ]
    rw [hcard]
    ring

theorem negs_copyAndFinSumCircuit
    (k : ℕ) {W_in C_out S_out : Type} [Fintype C_out] [Fintype S_out]
    (copySrc : C_out → W_in) (sumSrc : S_out → Fin (k + 1) → W_in) :
    (copyAndFinSumCircuit k copySrc sumSrc).negs = 0 := by
  induction k generalizing C_out with
  | zero =>
    have hempty :
        ((Finset.univ : Finset (C_out ⊕ S_out)).filter
          (fun cs =>
            (Sum.elim (fun c => AddOp.copy (copySrc c))
              (fun s => AddOp.copy (sumSrc s 0)) cs).isNeg = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro (c | s) _ <;> exact Bool.false_ne_true
    simp [copyAndFinSumCircuit, negs, hempty]
  | succ k ih =>
    have hempty :
        ((Finset.univ : Finset (C_out ⊕ S_out)).filter
          (fun cs =>
            (Sum.elim (fun c => AddOp.copy (Sum.inl (Sum.inl c)))
              (fun s => AddOp.add (Sum.inr s) (Sum.inl (Sum.inr s))) cs :
                AddOp ((C_out ⊕ S_out) ⊕ S_out)).isNeg = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro (c | s) _ <;> exact Bool.false_ne_true
    simp [copyAndFinSumCircuit, negs_comp, ih, negs, hempty]

/-- General `Fin m` multi-output summation gadget handling both `m = 0` (`0` adds via `.zero`)
and `m = k + 1` (`k * Fintype.card S_out = (m - 1) * Fintype.card S_out` adds). -/
def copyAndGeneralFinSumCircuit :
    (m : ℕ) → {W_in C_out S_out : Type} → [Fintype C_out] → [Fintype S_out] →
      (C_out → W_in) → (S_out → Fin m → W_in) → AddCircuit W_in (C_out ⊕ S_out)
  | 0, _, C_out, S_out, _, _, copySrc, _ =>
    .step inferInstance
      (Sum.elim (fun c => .copy (copySrc c)) (fun _ => .zero))
      (.id (C_out ⊕ S_out))
  | k + 1, _, _, _, _, _, copySrc, sumSrc =>
    copyAndFinSumCircuit k copySrc sumSrc

theorem eval_copyAndGeneralFinSumCircuit {R : Type*} [AddCommGroup R]
    (m : ℕ) {W_in C_out S_out : Type} [Fintype C_out] [Fintype S_out]
    (copySrc : C_out → W_in) (sumSrc : S_out → Fin m → W_in) (env : W_in → R) :
    (∀ c : C_out, (copyAndGeneralFinSumCircuit m copySrc sumSrc).eval env (.inl c) = env (copySrc c)) ∧
    (∀ s : S_out, (copyAndGeneralFinSumCircuit m copySrc sumSrc).eval env (.inr s) =
      ∑ r : Fin m, env (sumSrc s r)) := by
  cases m with
  | zero =>
    refine ⟨fun _ => rfl, fun s => ?_⟩
    simp [copyAndGeneralFinSumCircuit, eval, AddOp.eval]
  | succ k =>
    exact eval_copyAndFinSumCircuit k copySrc sumSrc env

theorem adds_copyAndGeneralFinSumCircuit
    (m : ℕ) {W_in C_out S_out : Type} [Fintype C_out] [Fintype S_out]
    (copySrc : C_out → W_in) (sumSrc : S_out → Fin m → W_in) :
    (copyAndGeneralFinSumCircuit m copySrc sumSrc).adds = (m - 1) * Fintype.card S_out := by
  cases m with
  | zero =>
    have hempty :
        ((Finset.univ : Finset (C_out ⊕ S_out)).filter
          (fun cs =>
            (Sum.elim (fun c => AddOp.copy (copySrc c))
              (fun _ : S_out => (AddOp.zero : AddOp W_in)) cs).isAdd = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro (c | s) _ <;> exact Bool.false_ne_true
    simp [copyAndGeneralFinSumCircuit, adds, hempty]
  | succ k =>
    simpa [copyAndGeneralFinSumCircuit] using adds_copyAndFinSumCircuit k copySrc sumSrc

theorem negs_copyAndGeneralFinSumCircuit
    (m : ℕ) {W_in C_out S_out : Type} [Fintype C_out] [Fintype S_out]
    (copySrc : C_out → W_in) (sumSrc : S_out → Fin m → W_in) :
    (copyAndGeneralFinSumCircuit m copySrc sumSrc).negs = 0 := by
  cases m with
  | zero =>
    have hempty :
        ((Finset.univ : Finset (C_out ⊕ S_out)).filter
          (fun cs =>
            (Sum.elim (fun c => AddOp.copy (copySrc c))
              (fun _ : S_out => (AddOp.zero : AddOp W_in)) cs).isNeg = true)) = ∅ := by
      rw [Finset.filter_eq_empty_iff]
      rintro (c | s) _ <;> exact Bool.false_ne_true
    simp [copyAndGeneralFinSumCircuit, negs, hempty]
  | succ k =>
    simpa [copyAndGeneralFinSumCircuit] using negs_copyAndFinSumCircuit k copySrc sumSrc

end AddCircuit

/-- Elementary algebraic ring gate over wire set `W` (`copy`, `zero`, `neg`, `add`, `sub`, `mul`). -/
inductive RingOp (W : Type) where
  | copy (w : W)
  | zero
  | neg (w : W)
  | add (w₁ w₂ : W)
  | sub (w₁ w₂ : W)
  | mul (w₁ w₂ : W)

namespace RingOp

def eval {R : Type*} [CommRing R] {W : Type} (env : W → R) : RingOp W → R
  | .copy w => env w
  | .zero => 0
  | .neg w => -(env w)
  | .add w₁ w₂ => env w₁ + env w₂
  | .sub w₁ w₂ => env w₁ - env w₂
  | .mul w₁ w₂ => env w₁ * env w₂

def isAdd {W : Type} : RingOp W → Bool
  | .add _ _ => true
  | .sub _ _ => true
  | _ => false

def isNeg {W : Type} : RingOp W → Bool
  | .neg _ => true
  | _ => false

def isMul {W : Type} : RingOp W → Bool
  | .mul _ _ => true
  | _ => false

def ofAddOp {W : Type} : AddOp W → RingOp W
  | .copy w => .copy w
  | .zero => .zero
  | .neg w => .neg w
  | .add w₁ w₂ => .add w₁ w₂
  | .sub w₁ w₂ => .sub w₁ w₂

@[simp] theorem eval_ofAddOp {R : Type*} [CommRing R] {W : Type} (op : AddOp W) (env : W → R) :
    (ofAddOp op).eval env = op.eval env := by
  cases op <;> rfl

@[simp] theorem isAdd_ofAddOp {W : Type} (op : AddOp W) :
    (ofAddOp op).isAdd = op.isAdd := by
  cases op <;> rfl

@[simp] theorem isNeg_ofAddOp {W : Type} (op : AddOp W) :
    (ofAddOp op).isNeg = op.isNeg := by
  cases op <;> rfl

@[simp] theorem isMul_ofAddOp {W : Type} (op : AddOp W) :
    (ofAddOp op).isMul = false := by
  cases op <;> rfl

end RingOp

/-- Universal multi-layer straight-line algebraic ring circuit from `W₁` to `W₂`, counting
exact multiplication gates (`muls`), binary addition/subtraction gates (`adds`), unary negation
gates (`negs`), and total binary arithmetic gates (`totalOps = muls + adds`). -/
inductive RingCircuit : Type → Type → Type 1 where
  | id (W : Type) : RingCircuit W W
  | step {W₁ W₂ W₃ : Type} (inst : Fintype W₂)
      (layer : W₂ → RingOp W₁) (rest : RingCircuit W₂ W₃) : RingCircuit W₁ W₃

namespace RingCircuit

def eval {R : Type*} [CommRing R] :
    {W₁ W₂ : Type} → RingCircuit W₁ W₂ → (W₁ → R) → (W₂ → R)
  | _, _, .id _, env => env
  | _, _, .step _ layer rest, env => rest.eval (fun w₂ => (layer w₂).eval env)

def muls : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0
  | _, _, .step inst layer rest =>
    ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isMul = true)).card + rest.muls

def adds : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0
  | _, _, .step inst layer rest =>
    ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isAdd = true)).card + rest.adds

def negs : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0
  | _, _, .step inst layer rest =>
    ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isNeg = true)).card + rest.negs

def totalOps {W₁ W₂ : Type} (c : RingCircuit W₁ W₂) : ℕ :=
  c.muls + c.adds

def comp : {W₁ W₂ W₃ : Type} → RingCircuit W₁ W₂ → RingCircuit W₂ W₃ → RingCircuit W₁ W₃
  | _, _, _, .id _, c₂ => c₂
  | _, _, _, .step inst layer rest, c₂ => .step inst layer (rest.comp c₂)

@[simp] theorem eval_comp {R : Type*} [CommRing R] {W₁ W₂ W₃ : Type}
    (c₁ : RingCircuit W₁ W₂) (c₂ : RingCircuit W₂ W₃) (env : W₁ → R) :
    (c₁.comp c₂).eval env = c₂.eval (c₁.eval env) := by
  induction c₁ with
  | id _ => rfl
  | step _ layer rest ih => simp [comp, eval, ih]

@[simp] theorem muls_comp {W₁ W₂ W₃ : Type}
    (c₁ : RingCircuit W₁ W₂) (c₂ : RingCircuit W₂ W₃) :
    (c₁.comp c₂).muls = c₁.muls + c₂.muls := by
  induction c₁ with
  | id _ => simp [comp, muls]
  | step _ layer rest ih => simp [comp, muls, ih, Nat.add_assoc]

@[simp] theorem adds_comp {W₁ W₂ W₃ : Type}
    (c₁ : RingCircuit W₁ W₂) (c₂ : RingCircuit W₂ W₃) :
    (c₁.comp c₂).adds = c₁.adds + c₂.adds := by
  induction c₁ with
  | id _ => simp [comp, adds]
  | step _ layer rest ih => simp [comp, adds, ih, Nat.add_assoc]

@[simp] theorem negs_comp {W₁ W₂ W₃ : Type}
    (c₁ : RingCircuit W₁ W₂) (c₂ : RingCircuit W₂ W₃) :
    (c₁.comp c₂).negs = c₁.negs + c₂.negs := by
  induction c₁ with
  | id _ => simp [comp, negs]
  | step _ layer rest ih => simp [comp, negs, ih, Nat.add_assoc]

/-- Embed any `AddCircuit` into a `RingCircuit` with `0` multiplications and identical additions/negations. -/
def ofAddCircuit : {W₁ W₂ : Type} → AddCircuit W₁ W₂ → RingCircuit W₁ W₂
  | _, _, .id W => .id W
  | _, _, .step inst layer rest => .step inst (fun w₂ => RingOp.ofAddOp (layer w₂)) (ofAddCircuit rest)

@[simp] theorem eval_ofAddCircuit {R : Type*} [CommRing R] {W₁ W₂ : Type}
    (c : AddCircuit W₁ W₂) (env : W₁ → R) :
    (ofAddCircuit c).eval env = c.eval env := by
  induction c with
  | id _ => rfl
  | step _ layer rest ih =>
    simp [ofAddCircuit, eval, AddCircuit.eval, ih, RingOp.eval_ofAddOp]

@[simp] theorem muls_ofAddCircuit {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) :
    (ofAddCircuit c).muls = 0 := by
  induction c with
  | id _ => rfl
  | step _ layer rest ih => simp [ofAddCircuit, muls, RingOp.isMul_ofAddOp, ih]

@[simp] theorem adds_ofAddCircuit {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) :
    (ofAddCircuit c).adds = c.adds := by
  induction c with
  | id _ => rfl
  | step _ layer rest ih => simp [ofAddCircuit, adds, AddCircuit.adds, RingOp.isAdd_ofAddOp, ih]

@[simp] theorem negs_ofAddCircuit {W₁ W₂ : Type} (c : AddCircuit W₁ W₂) :
    (ofAddCircuit c).negs = c.negs := by
  induction c with
  | id _ => rfl
  | step _ layer rest ih => simp [ofAddCircuit, negs, AddCircuit.negs, RingOp.isNeg_ofAddOp, ih]

end RingCircuit

/-! ## Part 10: End-to-End Blind Hidden-Direction, Tap-Profile, Baseline & Outlier Identification -/

/-- Exhaustive computable enumeration of `(ZMod 5)^d` constructed without pattern-matching helpers
so `Challenge` and `Solution` export identical kernel declaration ASTs. -/
def allVec5 (d : ℕ) : List (Vec5 d) :=
  Nat.rec [(fun i : Fin 0 => Fin.elim0 i)]
    (fun _ prev =>
      ([0, 1, 2, 3, 4] : List (ZMod 5)).flatMap fun a =>
        prev.map (fun v => Fin.cons a v))
    d

/-- Exhaustive computable list of canonical projective directions in `(ZMod 5)^d`. -/
def canonDirList (d : ℕ) : List (Vec5 d) :=
  (allVec5 d).filter (fun p => isCanonicalDir p)

/-- Empirical finite-difference shift-disagreement count `#{x ∈ 𝔽_5^d | obs (x + h) ≠ obs x}`
computed solely from the raw observations `obs`. -/
def shiftDisagreements {R : Type*} [DecidableEq R] {d : ℕ}
    (obs : Vec5 d → R) (h : Vec5 d) : ℕ :=
  ((Finset.univ : Finset (Vec5 d)).filter (fun x => obs (x + h) ≠ obs x)).card

/-- Blind kernel-direction estimator: selects a canonical projective direction `h ∈ canonDirs d`
minimizing `shiftDisagreements obs h` using only `obs` (no knowledge of `S`, `|S|`, or `r`). -/
def blindKernelDir {R : Type*} [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) : Vec5 d :=
  (canonDirList d).foldl
    (fun best h => if shiftDisagreements obs h < shiftDisagreements obs best then h else best)
    ((canonDirList d).headD 0)

/-- Blind 5-point affine-line denoiser via one-pass Boyer–Moore majority voting along
`blindKernelDir obs`, using only `obs`. -/
def blindDenoise {R : Type*} [AddCommGroup R] [DecidableEq R] {d : ℕ}
    (obs : Vec5 d → R) (x : Vec5 d) : R :=
  boyerMooreCandidate 0
    (List.ofFn (fun j : Fin 5 => obs (x + (j.val : ZMod 5) • blindKernelDir obs)))

/-- Blind Radon-contrast tap-profile estimator recovering the zero-anchored profile at every
candidate projective direction `q ∈ canonDirs d` and phase residue `t : ZMod 5` from `obs` alone. -/
def blindTapProfile {R : Type*} [CommRing R] [Invertible (5 : R)] [DecidableEq R] {d : ℕ}
    (obs : Vec5 d → R) (q : Vec5 d) (t : ZMod 5) : R :=
  if q ∈ canonDirs d ∧ t ≠ 0 then
    (⅟(5 : R)) ^ (d - 1) * (sliceSum (blindDenoise obs) q t - sliceSum (blindDenoise obs) q 0)
  else 0

/-- Blind active-direction support estimator recovering the hidden subset `S ⊆ canonDirs d`
from `obs` alone. -/
def blindActiveSupport {R : Type*} [CommRing R] [Invertible (5 : R)] [DecidableEq R] {d : ℕ}
    (obs : Vec5 d → R) : Finset (Vec5 d) :=
  (canonDirs d).filter (fun q => decide (∃ t : ZMod 5, blindTapProfile obs q t ≠ 0))

/-- Blind scalar baseline estimator from `obs` alone. -/
def blindBaseline {R : Type*} [AddCommGroup R] [DecidableEq R] {d : ℕ}
    (obs : Vec5 d → R) : R :=
  blindDenoise obs 0

/-- Blind sparse arbitrary-magnitude corruption estimator from `obs` alone. -/
def blindOutlierField {R : Type*} [AddCommGroup R] [DecidableEq R] {d : ℕ}
    (obs : Vec5 d → R) (x : Vec5 d) : R :=
  obs x - blindDenoise obs x

private theorem mem_zmod5_list : ∀ a : ZMod 5, a ∈ ([0, 1, 2, 3, 4] : List (ZMod 5)) := by
  decide

private theorem mem_allVec5 : ∀ {d : ℕ} (x : Vec5 d), x ∈ allVec5 d
  | 0, x => by
    have hx : x = (fun i : Fin 0 => Fin.elim0 i) := by
      funext i
      exact Fin.elim0 i
    simp [allVec5, hx]
  | d + 1, x => by
    change x ∈ ([0, 1, 2, 3, 4] : List (ZMod 5)).flatMap
      (fun a => (allVec5 d).map (fun v => Fin.cons a v))
    rw [List.mem_flatMap]
    refine ⟨x 0, mem_zmod5_list (x 0), ?_⟩
    rw [List.mem_map]
    exact ⟨Fin.tail x, mem_allVec5 (Fin.tail x), Fin.cons_self_tail x⟩

private theorem mem_canonDirList {d : ℕ} {p : Vec5 d} :
    p ∈ canonDirList d ↔ p ∈ canonDirs d := by
  simp [canonDirList, mem_allVec5, canonDirs]

private theorem stdBasis5_zero_mem_canonDirs {d : ℕ} (hd : 1 ≤ d) :
    stdBasis5 ⟨0, hd⟩ ∈ canonDirs d := by
  rw [mem_canonDirs]
  refine ⟨⟨0, hd⟩, ?_, ?_⟩
  · simp [stdBasis5]
  · intro j hj
    have hne : j ≠ ⟨0, hd⟩ := ne_of_gt hj
    simp [stdBasis5, hne]

private theorem foldl_min_spec {α : Type*} (score : α → ℕ) :
    ∀ (xs : List α) (init : α),
      let res := xs.foldl (fun best h => if score h < score best then h else best) init
      res ∈ init :: xs ∧ score res ≤ score init ∧ ∀ y ∈ xs, score res ≤ score y
  | [], init => ⟨List.mem_cons_self, le_rfl, fun _ hy => nomatch hy⟩
  | x :: xs, init => by
    let init' := if score x < score init then x else init
    have hstep := foldl_min_spec score xs init'
    have hinit'_mem : init' = x ∨ init' = init := by
      dsimp [init']
      split_ifs <;> [exact Or.inl rfl; exact Or.inr rfl]
    have hle_init : score init' ≤ score init := by
      dsimp [init']
      split_ifs with hlt
      · exact Nat.le_of_lt hlt
      · exact le_rfl
    have hle_x : score init' ≤ score x := by
      dsimp [init']
      split_ifs with hlt
      · exact le_rfl
      · exact Nat.not_lt.mp hlt
    refine ⟨?_, le_trans hstep.2.1 hle_init, ?_⟩
    · change xs.foldl (fun best h => if score h < score best then h else best) init' ∈ init :: x :: xs
      rcases List.mem_cons.mp hstep.1 with h_eq | h_tl
      · rcases hinit'_mem with hx | hi
        · rw [h_eq, hx]
          exact List.mem_cons_of_mem init List.mem_cons_self
        · rw [h_eq, hi]
          exact List.mem_cons_self
      · exact List.mem_cons_of_mem init (List.mem_cons_of_mem x h_tl)
    · intro y hy
      rcases List.mem_cons.mp hy with rfl | h_tl
      · exact le_trans hstep.2.1 hle_x
      · exact hstep.2.2 y h_tl

private theorem blindKernelDir_mem_and_min {R : Type*} [DecidableEq R] {d : ℕ}
    (hd : 1 ≤ d) (obs : Vec5 d → R) :
    blindKernelDir obs ∈ canonDirs d ∧
    ∀ h ∈ canonDirs d, shiftDisagreements obs (blindKernelDir obs) ≤ shiftDisagreements obs h := by
  have hne_mem : stdBasis5 ⟨0, hd⟩ ∈ canonDirList d :=
    mem_canonDirList.mpr (stdBasis5_zero_mem_canonDirs hd)
  cases hlist : canonDirList d with
  | nil =>
    rw [hlist] at hne_mem
    nomatch hne_mem
  | cons h₀ hs =>
    have hspec := foldl_min_spec (shiftDisagreements obs) (h₀ :: hs) h₀
    have hbd : blindKernelDir obs =
        (h₀ :: hs).foldl
          (fun best h => if shiftDisagreements obs h < shiftDisagreements obs best then h else best)
          h₀ := by
      simp [blindKernelDir, hlist]
    rw [hbd]
    refine ⟨?_, ?_⟩
    · apply mem_canonDirList.mp
      rw [hlist]
      rcases List.mem_cons.mp hspec.1 with heq | hmem
      · rw [heq]
        exact List.mem_cons_self
      · exact hmem
    · intro h hh
      have hh_list : h ∈ h₀ :: hs := by
        rw [← hlist]
        exact mem_canonDirList.mpr hh
      exact hspec.2.2 h hh_list

private theorem canonDirs_pair_linearIndependent {d : ℕ} {q p : Vec5 d}
    (hq : q ∈ canonDirs d) (hp : p ∈ canonDirs d) (hne : q ≠ p) :
    LinearIndependent (ZMod 5) (![q, p] : Fin 2 → Vec5 d) := by
  rw [Fintype.linearIndependent_iff]
  intro g hg
  have hsum : g 0 • q + g 1 • p = 0 := by
    simpa [Fin.sum_univ_two] using hg
  by_cases hg0 : g 0 = 0
  · have hp0 : g 1 • p = 0 := by simpa [hg0] using hsum
    have hg1 : g 1 = 0 := by
      by_contra h1
      apply canonDir_ne_zero hp
      funext i
      have hi := congrFun hp0 i
      simp only [Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hi
      exact (mul_eq_zero.mp hi).resolve_left h1
    intro i
    fin_cases i <;> assumption
  · by_cases hg1 : g 1 = 0
    · have hq0 : g 0 • q = 0 := by simpa [hg1] using hsum
      exact False.elim (canonDir_ne_zero hq (by
        funext i
        have hi := congrFun hq0 i
        simp only [Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hi
        exact (mul_eq_zero.mp hi).resolve_left hg0))
    · let c₀ : (ZMod 5)ˣ := Units.mk0 (g 0) hg0
      let c₁ : (ZMod 5)ˣ := Units.mk0 (-g 1) (neg_ne_zero.mpr hg1)
      have hscale : unitScale c₀ q = unitScale c₁ p := by
        funext i
        have hi := congrFun hsum i
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hi
        simp only [unitScale, c₀, c₁, Units.val_mk0]
        linear_combination hi
      have hqp := (unitScale_injective (mem_canonDirs.mp hq) (mem_canonDirs.mp hp) hscale).2
      exact False.elim (hne hqp)

private theorem sliceSum_other_canonDir_const {R : Type*} [CommRing R] {d : ℕ}
    {q p : Vec5 d} (hq : q ∈ canonDirs d) (hp : p ∈ canonDirs d) (hne : q ≠ p)
    (cp : ZMod 5 → R) (t : ZMod 5) :
    sliceSum (fun x => cp (dot5 p x)) q t =
      ((5 ^ (d - 2) : ℕ) : R) * ∑ u : ZMod 5, cp u := by
  have hli : LinearIndependent (ZMod 5) (![q, p] : Fin 2 → Vec5 d) :=
    canonDirs_pair_linearIndependent hq hp hne
  unfold sliceSum
  have hpart :
      ∑ x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 q x = t), cp (dot5 p x) =
      ∑ u ∈ (Finset.univ : Finset (ZMod 5)),
        ∑ x ∈ (Finset.univ.filter (fun x : Vec5 d => dot5 q x = t)).filter
          (fun x => dot5 p x = u), cp (dot5 p x) := by
    exact (Finset.sum_fiberwise_of_maps_to (fun _ _ => Finset.mem_univ _) _).symm
  rw [hpart, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro u _
  have hcongr :
      ∑ x ∈ (Finset.univ.filter (fun x : Vec5 d => dot5 q x = t)).filter
        (fun x => dot5 p x = u), cp (dot5 p x) =
      ∑ _x ∈ (Finset.univ.filter (fun x : Vec5 d => dot5 q x = t)).filter
        (fun x => dot5 p x = u), cp u := by
    apply Finset.sum_congr rfl
    intro x hx
    rw [(Finset.mem_filter.mp hx).2]
  rw [hcongr, Finset.sum_const, nsmul_eq_mul]
  have hset :
      (Finset.univ.filter (fun x : Vec5 d => dot5 q x = t)).filter (fun x => dot5 p x = u) =
      Finset.univ.filter
        (fun x : Vec5 d => dot5 ((![q, p] : Fin 2 → Vec5 d) 0) x = t ∧
          ∀ r : Fin 1, dot5 ((![q, p] : Fin 2 → Vec5 d) r.succ) x = (fun _ : Fin 1 => u) r) := by
    ext x
    simp
  rw [hset, (linearIndep_hyperplane_joint_fiber_card hli t (fun _ : Fin 1 => u)).2]

private theorem radon_contrast_canonDirs_exact {R : Type*} [CommRing R] {d : ℕ}
    {S : Finset (Vec5 d)} (hS : S ⊆ canonDirs d)
    (u_base : R) (c : Vec5 d → ZMod 5 → R) (hc0 : ∀ p : Vec5 d, c p 0 = 0)
    {q : Vec5 d} (hq : q ∈ canonDirs d) (t : ZMod 5) :
    let w : Vec5 d → R := fun x => u_base + ∑ p ∈ S, c p (dot5 p x)
    sliceSum w q t - sliceSum w q 0 =
      ((5 ^ (d - 1) : ℕ) : R) * (if q ∈ S then c q t else 0) := by
  dsimp only
  have hsplit : ∀ s : ZMod 5,
      sliceSum (fun x => u_base + ∑ p ∈ S, c p (dot5 p x)) q s =
      ((5 ^ (d - 1) : ℕ) : R) * u_base +
        ∑ p ∈ S, sliceSum (fun x => c p (dot5 p x)) q s := by
    intro s
    unfold sliceSum
    rw [Finset.sum_add_distrib, Finset.sum_const, hyperplane_fibre_card hq s,
      nsmul_eq_mul, Finset.sum_comm]
  rw [hsplit t, hsplit 0, add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  by_cases hqS : q ∈ S
  · simp only [hqS, ↓reduceIte]
    rw [← Finset.add_sum_erase S _ hqS]
    have hrest :
        ∑ p ∈ S.erase q,
          (sliceSum (fun x => c p (dot5 p x)) q t -
            sliceSum (fun x => c p (dot5 p x)) q 0) = 0 := by
      apply Finset.sum_eq_zero
      intro p hp_er
      have hpq : q ≠ p := Ne.symm (Finset.mem_erase.mp hp_er).1
      have hp_can : p ∈ canonDirs d := hS (Finset.mem_erase.mp hp_er).2
      rw [sliceSum_other_canonDir_const hq hp_can hpq (c p) t,
        sliceSum_other_canonDir_const hq hp_can hpq (c p) 0, sub_self]
    rw [hrest, add_zero]
    have hqt : sliceSum (fun x => c q (dot5 q x)) q t = ((5 ^ (d - 1) : ℕ) : R) * c q t := by
      unfold sliceSum
      have hc : ∑ x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 q x = t), c q (dot5 q x) =
          ∑ _x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 q x = t), c q t := by
        apply Finset.sum_congr rfl
        intro x hx
        rw [(Finset.mem_filter.mp hx).2]
      rw [hc, Finset.sum_const, hyperplane_fibre_card hq t, nsmul_eq_mul]
    have hq0 : sliceSum (fun x => c q (dot5 q x)) q 0 = 0 := by
      unfold sliceSum
      apply Finset.sum_eq_zero
      intro x hx
      rw [(Finset.mem_filter.mp hx).2, hc0 q]
    rw [hqt, hq0, sub_zero]
  · simp only [hqS, ↓reduceIte, mul_zero]
    apply Finset.sum_eq_zero
    intro p hpS
    have hpq : q ≠ p := fun h => hqS (h ▸ hpS)
    rw [sliceSum_other_canonDir_const hq (hS hpS) hpq (c p) t,
      sliceSum_other_canonDir_const hq (hS hpS) hpq (c p) 0, sub_self]

private theorem kernel_finset_card_ge {d : ℕ} (S : Finset (Vec5 d)) (hle : S.card ≤ d) :
    5 ^ (d - S.card) ≤
      ((Finset.univ : Finset (Vec5 d)).filter (fun z : Vec5 d => ∀ p ∈ S, dot5 p z = 0)).card := by
  let K := (Finset.univ : Finset (Vec5 d)).filter (fun z : Vec5 d => ∀ p ∈ S, dot5 p z = 0)
  let proj (x : Vec5 d) : S → ZMod 5 := fun p => dot5 p.1 x
  let Im := (Finset.univ : Finset (Vec5 d)).image proj
  have hpart : (Finset.univ : Finset (Vec5 d)).card =
      ∑ y ∈ Im, ((Finset.univ : Finset (Vec5 d)).filter (fun x => proj x = y)).card :=
    Finset.card_eq_sum_card_fiberwise (fun x hx => Finset.mem_image_of_mem proj hx)
  have hfib : ∀ y ∈ Im,
      ((Finset.univ : Finset (Vec5 d)).filter (fun x => proj x = y)).card = K.card := by
    intro y hy
    obtain ⟨x₀, _, rfl⟩ := Finset.mem_image.mp hy
    apply Finset.card_bij (fun x _ => x - x₀)
    · intro x hx
      have hpx : proj x = proj x₀ := (Finset.mem_filter.mp hx).2
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      intro p hp
      have hp_eq : dot5 p x = dot5 p x₀ := congrFun hpx ⟨p, hp⟩
      rw [dot5_sub_right, hp_eq, sub_self]
    · intro x₁ _ x₂ _ hsub
      exact sub_left_injective hsub
    · intro z hz
      have hzk : ∀ p ∈ S, dot5 p z = 0 := (Finset.mem_filter.mp hz).2
      refine ⟨x₀ + z, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, add_sub_cancel_left x₀ z⟩
      funext ⟨p, hp⟩
      dsimp [proj]
      have hadd : dot5 p (x₀ + z) = dot5 p x₀ + dot5 p z := by
        simpa using dot5_add_smul_right p x₀ z 1
      rw [hadd, hzk p hp, add_zero]
  rw [Finset.card_univ, card_vec5, Finset.sum_congr rfl hfib, Finset.sum_const,
    smul_eq_mul] at hpart
  have hIm_le : Im.card ≤ 5 ^ S.card := by
    calc Im.card ≤ Fintype.card (S → ZMod 5) := Finset.card_le_univ Im
      _ = 5 ^ S.card := by rw [Fintype.card_fun, ZMod.card 5, Fintype.card_coe]
  have hpow : 5 ^ S.card * 5 ^ (d - S.card) = 5 ^ d := by
    rw [← pow_add, Nat.add_sub_of_le hle]
  have hmul_le : 5 ^ S.card * 5 ^ (d - S.card) ≤ 5 ^ S.card * K.card := by
    rw [hpow, hpart]
    exact Nat.mul_le_mul_right K.card hIm_le
  exact Nat.le_of_mul_le_mul_left hmul_le (by positivity : 0 < 5 ^ S.card)

private theorem nonKernel_shift_support_ge {R : Type*} [CommRing R] [Invertible (5 : R)]
    [DecidableEq R] {d : ℕ} {S : Finset (Vec5 d)} (hS : S ⊆ canonDirs d) (hle : S.card ≤ d)
    (u_base : R) (c : Vec5 d → ZMod 5 → R) (hc0 : ∀ p : Vec5 d, c p 0 = 0)
    (hact_S : ∀ p ∈ S, ∃ t : ZMod 5, c p t ≠ 0)
    {h' : Vec5 d} (hnot_orth : ¬ ∀ p ∈ S, dot5 p h' = 0) :
    let w : Vec5 d → R := fun x => u_base + ∑ p ∈ S, c p (dot5 p x)
    5 ^ (d - S.card) ≤ ((Finset.univ : Finset (Vec5 d)).filter (fun x => w (x + h') ≠ w x)).card := by
  dsimp only
  let w : Vec5 d → R := fun x => u_base + ∑ p ∈ S, c p (dot5 p x)
  push_neg at hnot_orth
  obtain ⟨p₀, hp₀S, hδ⟩ := hnot_orth
  have hex_ne : ∃ x₀ : Vec5 d, w (x₀ + h') ≠ w x₀ := by
    by_contra hall_eq
    push_neg at hall_eq
    let u' : R := ∑ p ∈ S, (c p (dot5 p h') - c p 0)
    let c' : Vec5 d → ZMod 5 → R :=
      fun p u => (c p (u + dot5 p h') - c p u) - (c p (dot5 p h') - c p 0)
    have hc'0 : ∀ p : Vec5 d, c' p 0 = 0 := by
      intro p
      simp [c']
    have hdiff_eq : ∀ x : Vec5 d,
        u' + (∑ p ∈ S, c' p (dot5 p x)) = (0 : R) := by
      intro x
      have hwx : w (x + h') - w x = 0 := sub_eq_zero.mpr (hall_eq x)
      have hexp : w (x + h') - w x = u' + ∑ p ∈ S, c' p (dot5 p x) := by
        dsimp [w, u', c']
        rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro p _
        have hdot : dot5 p (x + h') = dot5 p x + dot5 p h' := by
          simpa using dot5_add_smul_right p x h' 1
        rw [hdot]
        ring
      rw [← hexp, hwx]
    have hradon : ∀ u : ZMod 5, c' p₀ u = 0 := by
      intro u
      have hrc := radon_contrast_canonDirs_exact hS u' c' hc'0 (hS hp₀S) u
      dsimp only at hrc
      simp only [hdiff_eq, hp₀S, ↓reduceIte] at hrc
      have hz0 : sliceSum (fun _ : Vec5 d => (0 : R)) p₀ u = 0 := by simp [sliceSum]
      have hz1 : sliceSum (fun _ : Vec5 d => (0 : R)) p₀ 0 = 0 := by simp [sliceSum]
      rw [hz0, hz1, sub_self] at hrc
      have hcast : ((5 ^ (d - 1) : ℕ) : R) = (5 : R) ^ (d - 1) := by push_cast; rfl
      rw [hcast] at hrc
      have hmul := congrArg (fun z => (⅟(5 : R)) ^ (d - 1) * z) hrc.symm
      simpa [← mul_assoc, ← mul_pow] using hmul
    let δ : ZMod 5 := dot5 p₀ h'
    let κ : R := c p₀ δ - c p₀ 0
    have hstep_const : ∀ u : ZMod 5, c p₀ (u + δ) - c p₀ u = κ := by
      intro u
      have hu := hradon u
      dsimp [c', δ, κ] at hu ⊢
      exact sub_eq_zero.mp hu
    have hsum_zero : (∑ u : ZMod 5, (c p₀ (u + δ) - c p₀ u)) = 0 := by
      rw [Finset.sum_sub_distrib]
      have hshift : (∑ u : ZMod 5, c p₀ (u + δ)) = ∑ u : ZMod 5, c p₀ u :=
        Equiv.sum_comp (Equiv.addRight δ) (c p₀)
      rw [hshift, sub_self]
    have h5κ : (5 : R) * κ = 0 := by
      have hconst_sum : (∑ _u : ZMod 5, κ) = (5 : R) * κ := by
        rw [Finset.sum_const, Finset.card_univ, ZMod.card 5, nsmul_eq_mul]
        norm_num
      rw [← hconst_sum, ← Finset.sum_congr rfl (fun u _ => hstep_const u), hsum_zero]
    have hκ0 : κ = 0 := by
      have hm := congrArg (fun z => ⅟(5 : R) * z) h5κ
      simpa [← mul_assoc] using hm
    have hper : ∀ n : ℕ, c p₀ ((n : ZMod 5) * δ) = 0 := by
      intro n
      induction n with
      | zero => simpa using hc0 p₀
      | succ n ih =>
        have hst := hstep_const ((n : ZMod 5) * δ)
        rw [hκ0] at hst
        have hadd_eq : ((n + 1 : ℕ) : ZMod 5) * δ = (n : ZMod 5) * δ + δ := by
          push_cast; ring
        rw [hadd_eq, sub_eq_zero.mp hst, ih]
    obtain ⟨t₀, ht₀⟩ := hact_S p₀ hp₀S
    apply ht₀
    have hgen : (((t₀ * δ⁻¹).val : ℕ) : ZMod 5) * δ = t₀ := by
      rw [ZMod.natCast_zmod_val, inv_mul_cancel_right₀ hδ]
    rw [← hgen]
    exact hper (t₀ * δ⁻¹).val
  obtain ⟨x₀, hx₀⟩ := hex_ne
  let K := (Finset.univ : Finset (Vec5 d)).filter (fun z : Vec5 d => ∀ p ∈ S, dot5 p z = 0)
  have hK_le : K.card ≤
      ((Finset.univ : Finset (Vec5 d)).filter (fun x => w (x + h') ≠ w x)).card := by
    apply Finset.card_le_card_of_injOn (fun z => x₀ + z)
    · intro z hz
      have hzk : ∀ p ∈ S, dot5 p z = 0 := (Finset.mem_filter.mp hz).2
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      have hw_z : ∀ y : Vec5 d, w (y + z) = w y := by
        intro y
        dsimp [w]
        congr 1
        apply Finset.sum_congr rfl
        intro p hp
        have hd_yz : dot5 p (y + z) = dot5 p y + dot5 p z := by
          simpa using dot5_add_smul_right p y z 1
        rw [hd_yz, hzk p hp, add_zero]
      have hcomm : x₀ + z + h' = x₀ + h' + z := by abel
      rw [hcomm, hw_z (x₀ + h'), hw_z x₀]
      exact hx₀
    · intro z₁ _ z₂ _ heq
      exact add_left_cancel heq
  exact le_trans (kernel_finset_card_ge S hle) hK_le

/-- **End-to-End Blind Hidden-Direction, Tap-Profile, Baseline & Outlier Operator Identification
(`blind_operator_direction_and_profile_identification_exact`):**
Over every `[CommRing R] [Invertible (5 : R)] [DecidableEq R]`, suppose an unknown hidden active
direction subset `S ⊆ canonDirs d` (`S.card < d`, with **no** `𝔽_5`-linear independence assumption
on `S`), unknown zero-anchored tap profiles `c : Vec5 d → ZMod 5 → R` (`c p 0 = 0`, active iff
`p ∈ S`), an unknown scalar baseline `u_base : R`, and an unknown sparse arbitrary-magnitude
corruption field `E : Vec5 d → R` generate the single observed table
`obs x = u_base + (∑ p ∈ S, c p (dot5 p x)) + E x`.
Under explicit noise identifiability (`4 * |supp(E)| < 5^(d - |S|)` and `≤ 2` corruptions per
5-point kernel line—unconditionally satisfied by any `≤ 2` arbitrary-magnitude spikes whenever
`|S| + 2 ≤ d`), the purely observation-driven computable estimators `blindKernelDir obs`,
`blindDenoise obs`, `blindActiveSupport obs`, `blindTapProfile obs`, `blindBaseline obs`, and
`blindOutlierField obs` (receiving **only `obs`**) achieve:
1. **Blind kernel-direction discovery:** `blindKernelDir obs ∈ canonDirs d` and `∀ p ∈ S, dot5 p (blindKernelDir obs) = 0`;
2. **Exact global wave denoising:** `∀ x, blindDenoise obs x = w x`;
3. **Exact hidden direction-set & tap-profile identification:** `blindActiveSupport obs = S` and
   `∀ q ∈ canonDirs d, ∀ t, blindTapProfile obs q t = c q t` (vanishing identically on all inactive directions `q ∉ S`);
4. **Exact baseline & outlier-field recovery:** `blindBaseline obs = u_base` and `∀ x, blindOutlierField obs x = E x`; and
5. **Canonical operator identifiability (uniqueness):** Any canonical zero-anchored decomposition
   `(u', S', c')` (`S' ⊆ canonDirs d` of arbitrary size) generating `w` satisfies `u' = u_base`,
   `S' = S`, and `c' = c` on `canonDirs d × ZMod 5`. -/
theorem blind_operator_direction_and_profile_identification_exact
    {R : Type*} [CommRing R] [Invertible (5 : R)] [DecidableEq R]
    {d : ℕ} {S : Finset (Vec5 d)} (hS : S ⊆ canonDirs d) (hmd : S.card < d)
    (u_base : R) (c : Vec5 d → ZMod 5 → R)
    (hc0 : ∀ p : Vec5 d, c p 0 = 0)
    (hact : ∀ p ∈ canonDirs d, p ∈ S ↔ ∃ t : ZMod 5, c p t ≠ 0)
    (E : Vec5 d → R)
    (hbudget : 4 * ((Finset.univ : Finset (Vec5 d)).filter (fun x => E x ≠ 0)).card < 5 ^ (d - S.card))
    (hline : ∀ h ∈ canonDirs d, (∀ p ∈ S, dot5 p h = 0) →
      ∀ x : Vec5 d, ((Finset.univ : Finset (ZMod 5)).filter (fun t => E (x + t • h) ≠ 0)).card ≤ 2) :
    let w : Vec5 d → R := fun x => u_base + ∑ p ∈ S, c p (dot5 p x)
    let obs : Vec5 d → R := fun x => w x + E x
    (blindKernelDir obs ∈ canonDirs d ∧ ∀ p ∈ S, dot5 p (blindKernelDir obs) = 0) ∧
    (∀ x : Vec5 d, blindDenoise obs x = w x) ∧
    (blindActiveSupport obs = S ∧
      ∀ q ∈ canonDirs d, ∀ t : ZMod 5, blindTapProfile obs q t = c q t) ∧
    (blindBaseline obs = u_base ∧
      (∀ x : Vec5 d, blindOutlierField obs x = E x) ∧
      (∀ x : Vec5 d,
        obs x = blindBaseline obs +
          (∑ q ∈ blindActiveSupport obs, blindTapProfile obs q (dot5 q x)) +
          blindOutlierField obs x)) ∧
    (∀ (u' : R) (S' : Finset (Vec5 d)) (c' : Vec5 d → ZMod 5 → R),
      S' ⊆ canonDirs d →
      (∀ p : Vec5 d, c' p 0 = 0) →
      (∀ p ∈ canonDirs d, p ∈ S' ↔ ∃ t : ZMod 5, c' p t ≠ 0) →
      (∀ x : Vec5 d, u' + (∑ p ∈ S', c' p (dot5 p x)) = w x) →
      u' = u_base ∧ S' = S ∧ ∀ q ∈ canonDirs d, ∀ t : ZMod 5, c' q t = c q t) := by
  dsimp only
  let w : Vec5 d → R := fun x => u_base + ∑ p ∈ S, c p (dot5 p x)
  let obs : Vec5 d → R := fun x => w x + E x
  have hd1 : 1 ≤ d := Nat.succ_le_of_lt (Nat.zero_lt_of_lt hmd)
  let Esupp := (Finset.univ : Finset (Vec5 d)).filter (fun x => E x ≠ 0)
  have hshift_card : ∀ h : Vec5 d,
      ((Finset.univ : Finset (Vec5 d)).filter (fun x => E (x + h) ≠ 0)).card = Esupp.card := by
    intro h
    apply Finset.card_bij (fun x _ => x + h)
    · intro x hx
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hx).2⟩
    · intro x₁ _ x₂ _ heq
      exact add_right_cancel heq
    · intro y hy
      exact ⟨y - h, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by
        simpa [sub_add_cancel] using (Finset.mem_filter.mp hy).2⟩, sub_add_cancel y h⟩
  have horth_upper : ∀ h : Vec5 d, (∀ p ∈ S, dot5 p h = 0) →
      shiftDisagreements obs h ≤ 2 * Esupp.card := by
    intro h horth
    have hsub : (Finset.univ : Finset (Vec5 d)).filter (fun x => obs (x + h) ≠ obs x) ⊆
        Esupp ∪ (Finset.univ : Finset (Vec5 d)).filter (fun x => E (x + h) ≠ 0) := by
      intro x hx
      have hne : obs (x + h) ≠ obs x := (Finset.mem_filter.mp hx).2
      rw [Finset.mem_union]
      by_contra hboth
      push_neg at hboth
      have hE1 : E x = 0 := by
        by_contra h1
        exact hboth.1 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1⟩)
      have hE2 : E (x + h) = 0 := by
        by_contra h2
        exact hboth.2 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h2⟩)
      have hw_eq : w (x + h) = w x := by
        dsimp [w]
        congr 1
        apply Finset.sum_congr rfl
        intro p hp
        have hd_xh : dot5 p (x + h) = dot5 p x + dot5 p h := by
          simpa using dot5_add_smul_right p x h 1
        rw [hd_xh, horth p hp, add_zero]
      apply hne
      dsimp [obs]
      rw [hw_eq, hE1, hE2]
    calc shiftDisagreements obs h
        ≤ (Esupp ∪ (Finset.univ : Finset (Vec5 d)).filter (fun x => E (x + h) ≠ 0)).card :=
          Finset.card_le_card hsub
      _ ≤ Esupp.card + ((Finset.univ : Finset (Vec5 d)).filter (fun x => E (x + h) ≠ 0)).card :=
          Finset.card_union_le _ _
      _ = 2 * Esupp.card := by rw [hshift_card h]; ring
  let eS : Fin S.card ≃ S := S.equivFin.symm
  have hex_orth : ∃ h₀ ∈ canonDirs d, ∀ p ∈ S, dot5 p h₀ = 0 := by
    obtain ⟨h₀, hh₀_mem, hh₀_orth⟩ := exists_canonDir_orth_subspace (fun i : Fin S.card => (eS i).1) hmd
    refine ⟨h₀, hh₀_mem, ?_⟩
    intro p hp
    simpa using hh₀_orth (eS.symm ⟨p, hp⟩)
  obtain ⟨h₀, hh₀_mem, hh₀_orth⟩ := hex_orth
  obtain ⟨hstar_mem, hstar_min⟩ := blindKernelDir_mem_and_min hd1 obs
  have hstar_le : shiftDisagreements obs (blindKernelDir obs) ≤ 2 * Esupp.card :=
    le_trans (hstar_min h₀ hh₀_mem) (horth_upper h₀ hh₀_orth)
  have hstar_orth : ∀ p ∈ S, dot5 p (blindKernelDir obs) = 0 := by
    by_contra hnot
    have hact_S : ∀ p ∈ S, ∃ t : ZMod 5, c p t ≠ 0 :=
      fun p hp => (hact p (hS hp)).mp hp
    have hlow := nonKernel_shift_support_ge hS (Nat.le_of_lt hmd) u_base c hc0 hact_S hnot
    change 5 ^ (d - S.card) ≤
      ((Finset.univ : Finset (Vec5 d)).filter
        (fun x => w (x + blindKernelDir obs) ≠ w x)).card at hlow
    have hbud : 4 * Esupp.card < 5 ^ (d - S.card) := hbudget
    have hsub_w : (Finset.univ : Finset (Vec5 d)).filter
          (fun x => w (x + blindKernelDir obs) ≠ w x) ⊆
        ((Finset.univ : Finset (Vec5 d)).filter
          (fun x => obs (x + blindKernelDir obs) ≠ obs x) ∪ Esupp) ∪
          (Finset.univ : Finset (Vec5 d)).filter (fun x => E (x + blindKernelDir obs) ≠ 0) := by
      intro x hx
      have hw_ne : w (x + blindKernelDir obs) ≠ w x := (Finset.mem_filter.mp hx).2
      rw [Finset.mem_union, Finset.mem_union]
      by_contra hnone
      push_neg at hnone
      have hobs_eq : obs (x + blindKernelDir obs) = obs x := by
        by_contra ho
        exact hnone.1.1 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, ho⟩)
      have hE1 : E x = 0 := by
        by_contra h1
        exact hnone.1.2 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h1⟩)
      have hE2 : E (x + blindKernelDir obs) = 0 := by
        by_contra h2
        exact hnone.2 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h2⟩)
      dsimp [obs] at hobs_eq
      rw [hE1, hE2, add_zero, add_zero] at hobs_eq
      exact hw_ne hobs_eq
    have hcard_w :
        ((Finset.univ : Finset (Vec5 d)).filter
          (fun x => w (x + blindKernelDir obs) ≠ w x)).card ≤
        shiftDisagreements obs (blindKernelDir obs) + 2 * Esupp.card := by
      calc ((Finset.univ : Finset (Vec5 d)).filter
              (fun x => w (x + blindKernelDir obs) ≠ w x)).card
          ≤ (((Finset.univ : Finset (Vec5 d)).filter
              (fun x => obs (x + blindKernelDir obs) ≠ obs x) ∪ Esupp) ∪
              (Finset.univ : Finset (Vec5 d)).filter
                (fun x => E (x + blindKernelDir obs) ≠ 0)).card :=
            Finset.card_le_card hsub_w
        _ ≤ ((Finset.univ : Finset (Vec5 d)).filter
              (fun x => obs (x + blindKernelDir obs) ≠ obs x) ∪ Esupp).card +
            ((Finset.univ : Finset (Vec5 d)).filter
              (fun x => E (x + blindKernelDir obs) ≠ 0)).card :=
            Finset.card_union_le _ _
        _ ≤ shiftDisagreements obs (blindKernelDir obs) + Esupp.card +
            ((Finset.univ : Finset (Vec5 d)).filter
              (fun x => E (x + blindKernelDir obs) ≠ 0)).card :=
            Nat.add_le_add_right (Finset.card_union_le _ _) _
        _ = shiftDisagreements obs (blindKernelDir obs) + 2 * Esupp.card := by
            rw [hshift_card (blindKernelDir obs)]; ring
    omega
  have hdenoise : ∀ x : Vec5 d, blindDenoise obs x = w x := by
    intro x
    unfold blindDenoise
    apply boyerMoore_recovers_strict_majority
    rw [List.length_ofFn, count_ofFn_eq_card_filter]
    let bad := (Finset.univ : Finset (ZMod 5)).filter
      (fun t => E (x + t • blindKernelDir obs) ≠ 0)
    have hbad_le : bad.card ≤ 2 := hline (blindKernelDir obs) hstar_mem hstar_orth x
    let good := (Finset.univ : Finset (ZMod 5)).filter
      (fun t => obs (x + t • blindKernelDir obs) = w x)
    have hcover : (Finset.univ : Finset (ZMod 5)) ⊆ good ∪ bad := by
      intro t _
      rw [Finset.mem_union]
      by_cases hEt : E (x + t • blindKernelDir obs) = 0
      · refine Or.inl (Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩)
        dsimp [obs, w]
        rw [hEt, add_zero]
        congr 1
        apply Finset.sum_congr rfl
        intro p hp
        rw [dot5_add_smul_right, hstar_orth p hp, mul_zero, add_zero]
      · exact Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hEt⟩)
    have h5_le : 5 ≤ good.card + bad.card := by
      calc 5 = (Finset.univ : Finset (ZMod 5)).card := by simp [ZMod.card 5]
        _ ≤ (good ∪ bad).card := Finset.card_le_card hcover
        _ ≤ good.card + bad.card := Finset.card_union_le good bad
    have hgood_fin :
        ((Finset.univ : Finset (Fin 5)).filter
          (fun j : Fin 5 => obs (x + (j.val : ZMod 5) • blindKernelDir obs) = w x)).card =
        good.card := by
      apply Finset.card_bij (fun (j : Fin 5) _ => (j.val : ZMod 5))
      · intro j hj
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hj).2⟩
      · intro j₁ _ j₂ _ heq
        apply Fin.ext
        have hv1 : ((j₁.val : ZMod 5)).val = j₁.val := ZMod.val_natCast_of_lt j₁.isLt
        have hv2 : ((j₂.val : ZMod 5)).val = j₂.val := ZMod.val_natCast_of_lt j₂.isLt
        rw [← hv1, ← hv2, heq]
      · intro t ht
        refine ⟨⟨t.val, t.val_lt⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩,
          ZMod.natCast_zmod_val t⟩
        simpa [ZMod.natCast_zmod_val] using (Finset.mem_filter.mp ht).2
    rw [hgood_fin]
    omega
  have hdenoise_fun : blindDenoise obs = w := funext hdenoise
  have hinv_proj : ∀ (S' : Finset (Vec5 d)) (u' : R) (c' : Vec5 d → ZMod 5 → R),
      S' ⊆ canonDirs d →
      (∀ p : Vec5 d, c' p 0 = 0) →
      (∀ p ∈ canonDirs d, p ∈ S' ↔ ∃ t : ZMod 5, c' p t ≠ 0) →
      ∀ q ∈ canonDirs d, ∀ t : ZMod 5,
        (if q ∈ canonDirs d ∧ t ≠ 0 then
          (⅟(5 : R)) ^ (d - 1) *
            (sliceSum (fun x => u' + ∑ p ∈ S', c' p (dot5 p x)) q t -
              sliceSum (fun x => u' + ∑ p ∈ S', c' p (dot5 p x)) q 0)
        else 0) = c' q t := by
    intro S' u' c' hS' hc'0 hact' q hq t
    by_cases ht0 : t = 0
    · subst ht0
      simp [hc'0 q]
    · rw [if_pos ⟨hq, ht0⟩]
      have hrc := radon_contrast_canonDirs_exact hS' u' c' hc'0 hq t
      dsimp only at hrc
      rw [hrc]
      have hcast : ((5 ^ (d - 1) : ℕ) : R) = (5 : R) ^ (d - 1) := by push_cast; rfl
      have hcancel : (⅟(5 : R)) ^ (d - 1) * (5 : R) ^ (d - 1) = 1 := by
        rw [← mul_pow, invOf_mul_self, one_pow]
      rw [hcast, ← mul_assoc, hcancel, one_mul]
      by_cases hqS' : q ∈ S'
      · rw [if_pos hqS']
      · rw [if_neg hqS']
        by_contra hne0
        exact hqS' ((hact' q hq).mpr ⟨t, Ne.symm hne0⟩)
  have hprof : ∀ q ∈ canonDirs d, ∀ t : ZMod 5, blindTapProfile obs q t = c q t := by
    intro q hq t
    unfold blindTapProfile
    rw [hdenoise_fun]
    exact hinv_proj S u_base c hS hc0 hact q hq t
  have hsupp : blindActiveSupport obs = S := by
    ext q
    simp only [blindActiveSupport, Finset.mem_filter]
    constructor
    · rintro ⟨hq, hdec⟩
      rw [decide_eq_true_eq] at hdec
      obtain ⟨t, ht⟩ := hdec
      rw [hprof q hq t] at ht
      exact (hact q hq).mpr ⟨t, ht⟩
    · intro hqS
      have hq : q ∈ canonDirs d := hS hqS
      refine ⟨hq, decide_eq_true_eq.mpr ?_⟩
      obtain ⟨t, ht⟩ := (hact q hq).mp hqS
      exact ⟨t, by rw [hprof q hq t]; exact ht⟩
  have hbase : blindBaseline obs = u_base := by
    unfold blindBaseline
    rw [hdenoise 0]
    dsimp [w]
    have hz : ∑ p ∈ S, c p (dot5 p 0) = 0 := by
      apply Finset.sum_eq_zero
      intro p _
      rw [dot5_zero_right, hc0 p]
    rw [hz, add_zero]
  have hout : ∀ x : Vec5 d, blindOutlierField obs x = E x := by
    intro x
    unfold blindOutlierField
    rw [hdenoise x]
    dsimp [obs]
    abel
  have hrecon : ∀ x : Vec5 d,
      obs x = blindBaseline obs +
        (∑ q ∈ blindActiveSupport obs, blindTapProfile obs q (dot5 q x)) +
        blindOutlierField obs x := by
    intro x
    rw [hbase, hsupp, hout x]
    have hsum_eq : ∑ q ∈ S, blindTapProfile obs q (dot5 q x) =
        ∑ q ∈ S, c q (dot5 q x) := by
      apply Finset.sum_congr rfl
      intro q hqS
      exact hprof q (hS hqS) (dot5 q x)
    rw [hsum_eq]
  refine ⟨⟨hstar_mem, hstar_orth⟩, hdenoise, ⟨hsupp, hprof⟩, ⟨hbase, hout, hrecon⟩, ?_⟩
  intro u' S' c' hS' hc'0 hact' hw'
  have hw'_fun : (fun x => u' + ∑ p ∈ S', c' p (dot5 p x)) = w := funext hw'
  have hc'_eq : ∀ q ∈ canonDirs d, ∀ t : ZMod 5, c' q t = c q t := by
    intro q hq t
    have h1 := hinv_proj S' u' c' hS' hc'0 hact' q hq t
    have h2 := hinv_proj S u_base c hS hc0 hact q hq t
    rw [hw'_fun] at h1
    exact h1.symm.trans h2
  have hS'_eq : S' = S := by
    ext q
    constructor
    · intro hqS'
      have hq : q ∈ canonDirs d := hS' hqS'
      obtain ⟨t, ht⟩ := (hact' q hq).mp hqS'
      rw [hc'_eq q hq t] at ht
      exact (hact q hq).mpr ⟨t, ht⟩
    · intro hqS
      have hq : q ∈ canonDirs d := hS hqS
      obtain ⟨t, ht⟩ := (hact q hq).mp hqS
      rw [← hc'_eq q hq t] at ht
      exact (hact' q hq).mpr ⟨t, ht⟩
  have hu'_eq : u' = u_base := by
    have h0 := hw' 0
    change u' + (∑ p ∈ S', c' p (dot5 p 0)) = u_base + (∑ p ∈ S, c p (dot5 p 0)) at h0
    have hz1 : ∑ p ∈ S', c' p (dot5 p 0) = 0 := by
      apply Finset.sum_eq_zero
      intro p _; rw [dot5_zero_right, hc'0 p]
    have hz2 : ∑ p ∈ S, c p (dot5 p 0) = 0 := by
      apply Finset.sum_eq_zero
      intro p _; rw [dot5_zero_right, hc0 p]
    rw [hz1, hz2, add_zero, add_zero] at h0
    exact h0
  exact ⟨hu'_eq, hS'_eq, hc'_eq⟩

end PaperProofs.HyperplaneIncidence

end
