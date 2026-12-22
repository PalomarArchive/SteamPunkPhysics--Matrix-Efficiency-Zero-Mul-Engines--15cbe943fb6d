module
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Algebra.GroupWithZero.Units.Fintype
public import Mathlib.Data.Finset.Max
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.LinearAlgebra.Basis.VectorSpace
public import Mathlib.Tactic
/-! # Challenge Statements: Counted Sub-`N^(9/4)` Incidence Circuits, Blind `𝔽_5^d` Operator Identification, and Optimal / Sub-Cubic Zero-Multiplier Shared-Ternary Horner Circuits
Eleven principal theorems across three groups: (1) `Sub225Complexity` counted `[AddCommGroup R]` and `[CommRing R]` circuits breaking `N^(9/4)` and `(1/2) N^(9/4)` on `𝔽_5^d` incidence operators (`< (1/2) N^(9/4)` muls at `N = 15,625` for 4-tap and `k + e ≤ 2` hybrid, eventual `< (1/2) N^(9/4)` total gates for fixed `(k, e)`);
(2) `HyperplaneIncidence` `[Invertible (5 : R)]` reconstruction, slice/line denoising, and end-to-end blind recovery for `|S| < d` under `4 |supp(E)| < 5^(d - |S|)` and `≤ 2` corruptions on every 5-point affine line in every canonical direction orthogonal to `S` (common canonical kernel direction and unique zero-anchored decomposition);
(3) `SharedTernaryHorner` NAF sparsity, tight `(3^b - 1)/2 - b` minimax table optimality (`b ≥ 1`), general-`b` sub-cubic `o(N^3)` bounded-weight `AddCircuit`s, zero-skipping NAF dominance over `F`-bit binary active-plane sums on `±(2^F - 1)` matrices, and `b = 5` finite thresholds (`N ≥ 80` / `N ≥ 140`). -/
@[expose] public section
namespace PaperProofs.HyperplaneIncidence
open scoped BigOperators
instance factPrime5 : Fact (Nat.Prime 5) := ⟨by decide⟩
abbrev Vec5 (d : ℕ) := Fin d → ZMod 5
def mu5 (d : ℕ) : ℕ := (5 ^ (d - 1) - 1) / 4
def IsCanonicalDir {d : ℕ} (p : Vec5 d) : Prop := ∃ m : Fin d, p m = 1 ∧ ∀ j : Fin d, m < j → p j = 0
instance {d : ℕ} (p : Vec5 d) : Decidable (IsCanonicalDir p) := by unfold IsCanonicalDir; infer_instance
def isCanonicalDir {d : ℕ} (p : Vec5 d) : Bool := decide (IsCanonicalDir p)
def canonDirs (d : ℕ) : Finset (Vec5 d) := Finset.univ.filter (fun p => isCanonicalDir p = true)
def dot5 {d : ℕ} (p x : Vec5 d) : ZMod 5 := ∑ i : Fin d, p i * x i
def totalSum {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) : R := ∑ x : Vec5 d, f x
def sliceSum {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) (p : Vec5 d) (t : ZMod 5) : R := ∑ x ∈ Finset.univ.filter (fun x : Vec5 d => dot5 p x = t), f x
def pooled {R : Type*} [AddCommMonoid R] {d : ℕ} (f : Vec5 d → R) (y : Vec5 d) : R := ∑ p ∈ canonDirs d, sliceSum f p (dot5 p y)
def hyperplaneSlice {d : ℕ} (p₀ : Vec5 d) (t : ZMod 5) : Finset (Vec5 d) := Finset.univ.filter (fun x : Vec5 d => dot5 p₀ x = t)
def IsStrictModeOn {α R : Type*} [DecidableEq R] (S : Finset α) (f : α → R) (m_star : R) : Prop := ∀ w : R, w ≠ m_star → (S.filter (fun x => f x = w)).card < (S.filter (fun x => f x = m_star)).card
theorem slice_mode_diff_recovers_tap_exact {R : Type*} [AddCommGroup R] [DecidableEq R]
    {d m : ℕ} {p : Fin (m + 1) → Vec5 d} (hp : LinearIndependent (ZMod 5) p)
    (u_base : R) (c : ZMod 5 → R) (g : Fin m → ZMod 5 → R) (E : Vec5 d → R) (m_star : R) (r : ℕ) (t : ZMod 5)
    (hmargin : ∀ v : R, v ≠ m_star →
      (Finset.univ.filter (fun u : Fin m → ZMod 5 => (∑ j : Fin m, g j (u j)) = v)).card * 5 ^ (d - (m + 1)) + 2 * r <
      (Finset.univ.filter (fun u : Fin m → ZMod 5 => (∑ j : Fin m, g j (u j)) = m_star)).card * 5 ^ (d - (m + 1)))
    (hsupp_t : ((hyperplaneSlice (p 0) t).filter (fun x => E x ≠ 0)).card ≤ r)
    (hsupp_0 : ((hyperplaneSlice (p 0) 0).filter (fun x => E x ≠ 0)).card ≤ r) :
    let η : Vec5 d → R := fun x => ∑ j : Fin m, g j (dot5 (p j.succ) x)
    let rowVal : Vec5 d → R := fun x => u_base + c (dot5 (p 0) x) + η x + E x
    IsStrictModeOn (hyperplaneSlice (p 0) t) rowVal (u_base + c t + m_star) ∧
    IsStrictModeOn (hyperplaneSlice (p 0) 0) rowVal (u_base + c 0 + m_star) ∧
    (∀ mode_t mode_0 : R,
      IsStrictModeOn (hyperplaneSlice (p 0) t) rowVal mode_t →
      IsStrictModeOn (hyperplaneSlice (p 0) 0) rowVal mode_0 → mode_t - mode_0 = c t - c 0) := by sorry
theorem affineLine_five_point_mode_denoises_exact {R : Type*} [AddCommGroup R] [DecidableEq R]
    {d m : ℕ} (p : Fin m → Vec5 d) (hmd : m < d) (u_base : R) (g : Fin m → ZMod 5 → R) (E : Vec5 d → R) :
    let w : Vec5 d → R := fun y => u_base + ∑ s : Fin m, g s (dot5 (p s) y)
    ∃ h : Vec5 d, h ∈ canonDirs d ∧ (∀ s : Fin m, dot5 (p s) h = 0) ∧
      ∀ x : Vec5 d, (((Finset.univ : Finset (ZMod 5)).filter (fun t => E (x + t • h) ≠ 0)).card ≤ 2) →
        IsStrictModeOn (Finset.univ : Finset (ZMod 5)) (fun t : ZMod 5 => w (x + t • h) + E (x + t • h)) (w x) ∧
        (∀ m_line : R, IsStrictModeOn (Finset.univ : Finset (ZMod 5)) (fun t : ZMod 5 => w (x + t • h) + E (x + t • h)) m_line → m_line = w x) := by sorry
theorem invertible5_incidence_reconstruction_exact {R : Type*} [CommRing R] [Invertible (5 : R)]
    {d : ℕ} (hd : 1 ≤ d) (f : Vec5 d → R) (y : Vec5 d) :
    (⅟(5 : R)) ^ (d - 1) * (pooled f y - (mu5 d : R) * totalSum f) = f y ∧
    f y = -(⅟(5 : R)) ^ (d - 1) * (mu5 d : R) * totalSum f + ∑ p ∈ canonDirs d, (⅟(5 : R)) ^ (d - 1) * sliceSum f p (dot5 p y) := by sorry
def boyerMooreStep {α : Type*} [DecidableEq α] (st : α × ℕ) (y : α) : α × ℕ :=
  if st.2 = 0 then (y, 1) else if y = st.1 then (st.1, st.2 + 1) else (st.1, st.2 - 1)
def boyerMooreCandidate {α : Type*} [DecidableEq α] (default : α) (l : List α) : α := (l.foldl boyerMooreStep (default, 0)).1
def allVec5 (d : ℕ) : List (Vec5 d) :=
  Nat.rec [(fun i : Fin 0 => Fin.elim0 i)] (fun _ prev => ([0, 1, 2, 3, 4] : List (ZMod 5)).flatMap fun a => prev.map (fun v => Fin.cons a v)) d
def canonDirList (d : ℕ) : List (Vec5 d) := (allVec5 d).filter (fun p => isCanonicalDir p)
def shiftDisagreements {R : Type*} [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) (h : Vec5 d) : ℕ :=
  ((Finset.univ : Finset (Vec5 d)).filter (fun x => obs (x + h) ≠ obs x)).card
def blindKernelDir {R : Type*} [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) : Vec5 d :=
  (canonDirList d).foldl (fun best h => if shiftDisagreements obs h < shiftDisagreements obs best then h else best) ((canonDirList d).headD 0)
def blindDenoise {R : Type*} [AddCommGroup R] [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) (x : Vec5 d) : R :=
  boyerMooreCandidate 0 (List.ofFn (fun j : Fin 5 => obs (x + (j.val : ZMod 5) • blindKernelDir obs)))
def blindTapProfile {R : Type*} [CommRing R] [Invertible (5 : R)] [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) (q : Vec5 d) (t : ZMod 5) : R :=
  if q ∈ canonDirs d ∧ t ≠ 0 then (⅟(5 : R)) ^ (d - 1) * (sliceSum (blindDenoise obs) q t - sliceSum (blindDenoise obs) q 0) else 0
def blindActiveSupport {R : Type*} [CommRing R] [Invertible (5 : R)] [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) : Finset (Vec5 d) :=
  (canonDirs d).filter (fun q => decide (∃ t : ZMod 5, blindTapProfile obs q t ≠ 0))
def blindBaseline {R : Type*} [AddCommGroup R] [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) : R := blindDenoise obs 0
def blindOutlierField {R : Type*} [AddCommGroup R] [DecidableEq R] {d : ℕ} (obs : Vec5 d → R) (x : Vec5 d) : R := obs x - blindDenoise obs x
theorem blind_operator_direction_and_profile_identification_exact
    {R : Type*} [CommRing R] [Invertible (5 : R)] [DecidableEq R]
    {d : ℕ} {S : Finset (Vec5 d)} (hS : S ⊆ canonDirs d) (hmd : S.card < d)
    (u_base : R) (c : Vec5 d → ZMod 5 → R) (hc0 : ∀ p : Vec5 d, c p 0 = 0)
    (hact : ∀ p ∈ canonDirs d, p ∈ S ↔ ∃ t : ZMod 5, c p t ≠ 0) (E : Vec5 d → R)
    (hbudget : 4 * ((Finset.univ : Finset (Vec5 d)).filter (fun x => E x ≠ 0)).card < 5 ^ (d - S.card))
    (hline : ∀ h ∈ canonDirs d, (∀ p ∈ S, dot5 p h = 0) →
      ∀ x : Vec5 d, ((Finset.univ : Finset (ZMod 5)).filter (fun t => E (x + t • h) ≠ 0)).card ≤ 2) :
    let w : Vec5 d → R := fun x => u_base + ∑ p ∈ S, c p (dot5 p x)
    let obs : Vec5 d → R := fun x => w x + E x
    (blindKernelDir obs ∈ canonDirs d ∧ ∀ p ∈ S, dot5 p (blindKernelDir obs) = 0) ∧
    (∀ x : Vec5 d, blindDenoise obs x = w x) ∧
    (blindActiveSupport obs = S ∧ ∀ q ∈ canonDirs d, ∀ t : ZMod 5, blindTapProfile obs q t = c q t) ∧
    (blindBaseline obs = u_base ∧ (∀ x : Vec5 d, blindOutlierField obs x = E x) ∧
      (∀ x : Vec5 d, obs x = blindBaseline obs + (∑ q ∈ blindActiveSupport obs, blindTapProfile obs q (dot5 q x)) + blindOutlierField obs x)) ∧
    (∀ (u' : R) (S' : Finset (Vec5 d)) (c' : Vec5 d → ZMod 5 → R),
      S' ⊆ canonDirs d → (∀ p : Vec5 d, c' p 0 = 0) → (∀ p ∈ canonDirs d, p ∈ S' ↔ ∃ t : ZMod 5, c' p t ≠ 0) →
      (∀ x : Vec5 d, u' + (∑ p ∈ S', c' p (dot5 p x)) = w x) →
      u' = u_base ∧ S' = S ∧ ∀ q ∈ canonDirs d, ∀ t : ZMod 5, c' q t = c q t) := by sorry
inductive AddOp (W : Type) where | copy (w : W) | zero | neg (w : W) | add (w₁ w₂ : W) | sub (w₁ w₂ : W)
namespace AddOp
def eval {R : Type*} [AddCommGroup R] {W : Type} (env : W → R) : AddOp W → R
  | .copy w => env w | .zero => 0 | .neg w => -(env w) | .add w₁ w₂ => env w₁ + env w₂ | .sub w₁ w₂ => env w₁ - env w₂
def isAdd {W : Type} : AddOp W → Bool | .add _ _ => true | .sub _ _ => true | _ => false
def isNeg {W : Type} : AddOp W → Bool | .neg _ => true | _ => false
end AddOp
inductive AddCircuit : Type → Type → Type 1 where
  | id (W : Type) : AddCircuit W W
  | step {W₁ W₂ W₃ : Type} (inst : Fintype W₂) (layer : W₂ → AddOp W₁) (rest : AddCircuit W₂ W₃) : AddCircuit W₁ W₃
namespace AddCircuit
def eval {R : Type*} [AddCommGroup R] : {W₁ W₂ : Type} → AddCircuit W₁ W₂ → (W₁ → R) → (W₂ → R)
  | _, _, .id _, env => env | _, _, .step _ layer rest, env => rest.eval (fun w₂ => (layer w₂).eval env)
def adds : {W₁ W₂ : Type} → AddCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0 | _, _, .step inst layer rest => ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isAdd = true)).card + rest.adds
def negs : {W₁ W₂ : Type} → AddCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0 | _, _, .step inst layer rest => ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isNeg = true)).card + rest.negs
end AddCircuit
inductive RingOp (W : Type) where | copy (w : W) | zero | neg (w : W) | add (w₁ w₂ : W) | sub (w₁ w₂ : W) | mul (w₁ w₂ : W)
namespace RingOp
def eval {R : Type*} [CommRing R] {W : Type} (env : W → R) : RingOp W → R
  | .copy w => env w | .zero => 0 | .neg w => -(env w) | .add w₁ w₂ => env w₁ + env w₂ | .sub w₁ w₂ => env w₁ - env w₂ | .mul w₁ w₂ => env w₁ * env w₂
def isAdd {W : Type} : RingOp W → Bool | .add _ _ => true | .sub _ _ => true | _ => false
def isNeg {W : Type} : RingOp W → Bool | .neg _ => true | _ => false
def isMul {W : Type} : RingOp W → Bool | .mul _ _ => true | _ => false
end RingOp
inductive RingCircuit : Type → Type → Type 1 where
  | id (W : Type) : RingCircuit W W
  | step {W₁ W₂ W₃ : Type} (inst : Fintype W₂) (layer : W₂ → RingOp W₁) (rest : RingCircuit W₂ W₃) : RingCircuit W₁ W₃
namespace RingCircuit
def eval {R : Type*} [CommRing R] : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → (W₁ → R) → (W₂ → R)
  | _, _, .id _, env => env | _, _, .step _ layer rest, env => rest.eval (fun w₂ => (layer w₂).eval env)
def muls : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0 | _, _, .step inst layer rest => ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isMul = true)).card + rest.muls
def adds : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0 | _, _, .step inst layer rest => ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isAdd = true)).card + rest.adds
def negs : {W₁ W₂ : Type} → RingCircuit W₁ W₂ → ℕ
  | _, _, .id _ => 0 | _, _, .step inst layer rest => ((@Finset.univ _ inst).filter (fun w₂ => (layer w₂).isNeg = true)).card + rest.negs
def totalOps {W₁ W₂ : Type} (c : RingCircuit W₁ W₂) : ℕ := c.muls + c.adds
end RingCircuit
end PaperProofs.HyperplaneIncidence
namespace PaperProofs.Sub225Complexity
open scoped BigOperators
open PaperProofs.HyperplaneIncidence
def orderN (d : ℕ) : ℕ := 5 ^ d
def hybridMuls (d k e : ℕ) : ℕ := (2 + k + e) * (orderN d) ^ 2
def prunedRadixAddsPerVec : ℕ → ℕ | 0 => 0 | 1 => 4 | m + 2 => 20 * m * 5 ^ (m + 2) + 104
def hybridTotalOps (d k e : ℕ) : ℕ := 20 * d * (orderN d) ^ 2 + (5 + 2 * k + 2 * e) * (orderN d) ^ 2
def hybridPrunedTotalOps (d k e : ℕ) : ℕ := prunedRadixAddsPerVec d * orderN d + (5 + 2 * k + 2 * e) * (orderN d) ^ 2
def projectivePrefixIntermediate : ℕ → ℕ | 0 => 0 | s + 1 => 5 * projectivePrefixIntermediate s + 4 + 25 * (5 ^ s - 1)
def projectivePrefixForward (s : ℕ) : ℕ := 5 * projectivePrefixIntermediate s + 4 + 20 * (5 ^ s - 1)
def projectivePrefixFourTapOps (s : ℕ) : ℕ := 5 ^ (s + 1) * (projectivePrefixForward s + 7 * 5 ^ (s + 1))
theorem counted_projectivePrefix_radix5_addCircuit_exact (s : ℕ) :
    ∃ C : AddCircuit (Vec5 (s + 1)) (Unit ⊕ ({p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)} × {t : ZMod 5 // t ≠ 0})),
      (∀ {R : Type} [AddCommGroup R] (f : Vec5 (s + 1) → R),
        C.eval f (.inl ()) = totalSum f ∧
        ∀ (p : {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)}) (t : {t : ZMod 5 // t ≠ 0}), C.eval f (.inr (p, t)) = sliceSum f p.1 t.1) ∧
      C.negs = 0 ∧ C.adds = projectivePrefixForward s ∧
      4 * C.adds + 25 * 5 ^ (s + 1) = 20 * (s + 1) * 5 ^ (s + 1) + 41 ∧ (2 ≤ s → C.adds < prunedRadixAddsPerVec (s + 1)) := by sorry
def pureFourTapMatrix {R : Type*} [AddCommMonoid R] {d : ℕ}
    (p_tap : Vec5 d → Fin 4 → {p : Vec5 d // p ∈ canonDirs d})
    (t_tap : Vec5 d → Fin 4 → {t : ZMod 5 // t ≠ 0}) (w_tap : Vec5 d → Fin 4 → R) : Matrix (Vec5 d) (Vec5 d) R :=
  Matrix.of fun i x => ∑ r : Fin 4, if dot5 (p_tap i r).1 x = (t_tap i r).1 then w_tap i r else 0
def hybridIncidenceMatrix {R : Type*} [AddCommMonoid R] {d k e : ℕ}
    (u v : Vec5 d → R) (p_tap : Vec5 d → Fin k → {p : Vec5 d // p ∈ canonDirs d})
    (t_tap : Vec5 d → Fin k → {t : ZMod 5 // t ≠ 0}) (w_tap : Vec5 d → Fin k → R)
    (col_res : Vec5 d → Fin e → Vec5 d) (w_res : Vec5 d → Fin e → R) : Matrix (Vec5 d) (Vec5 d) R :=
  Matrix.of fun i x => u i + v x + (∑ r : Fin k, if dot5 (p_tap i r).1 x = (t_tap i r).1 then w_tap i r else 0) +
    (∑ q : Fin e, if x = col_res i q then w_res i q else 0)
theorem counted_pureFourTap_ringCircuit_crossings_exact :
    (∀ (s : ℕ) (p_tap : Vec5 (s + 1) → Fin 4 → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
       (t_tap : Vec5 (s + 1) → Fin 4 → {t : ZMod 5 // t ≠ 0}),
      ∃ C : RingCircuit ((Vec5 (s + 1) × Fin 4) ⊕ (Vec5 (s + 1) × Vec5 (s + 1))) (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R] (w_tap : Vec5 (s + 1) → Fin 4 → R)
           (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R) (i j : Vec5 (s + 1)),
          C.eval (Sum.elim (fun ir => w_tap ir.1 ir.2) (fun xj => B xj.1 xj.2)) (i, j) = (pureFourTapMatrix p_tap t_tap w_tap * B) i j) ∧
        C.negs = 0 ∧ C.muls = 4 * (5 ^ (s + 1)) ^ 2 ∧ C.totalOps = projectivePrefixFourTapOps s) ∧
    (2 * (4 * (5 ^ 6) ^ 2)) ^ 4 < (5 ^ 6) ^ 9 ∧ projectivePrefixFourTapOps 5 = 7507484375 ∧
    (5 ^ 9) ^ 9 ≤ (projectivePrefixFourTapOps 8) ^ 4 ∧ (projectivePrefixFourTapOps 9) ^ 4 < (5 ^ 10) ^ 9 ∧
    (5 ^ 11) ^ 9 ≤ (2 * projectivePrefixFourTapOps 10) ^ 4 ∧ (2 * projectivePrefixFourTapOps 11) ^ 4 < (5 ^ 12) ^ 9 := by sorry
abbrev HybridCircuitIn (d k e : ℕ) := Vec5 d ⊕ Vec5 d ⊕ (Vec5 d × Fin k) ⊕ (Vec5 d × Fin e) ⊕ (Vec5 d × Vec5 d)
theorem counted_hybrid_incidence_ringCircuit_sub225_exact (k e : ℕ) :
    (∀ (s : ℕ) (p_tap : Vec5 (s + 1) → Fin k → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
       (t_tap : Vec5 (s + 1) → Fin k → {t : ZMod 5 // t ≠ 0}) (col_res : Vec5 (s + 1) → Fin e → Vec5 (s + 1)),
      ∃ C : RingCircuit (HybridCircuitIn (s + 1) k e) (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R] (u v : Vec5 (s + 1) → R) (w_tap : Vec5 (s + 1) → Fin k → R)
           (w_res : Vec5 (s + 1) → Fin e → R) (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R) (i j : Vec5 (s + 1)),
          C.eval (Sum.elim u (Sum.elim v (Sum.elim (fun ir => w_tap ir.1 ir.2)
            (Sum.elim (fun iq => w_res iq.1 iq.2) (fun xj => B xj.1 xj.2))))) (i, j) =
            (hybridIncidenceMatrix u v p_tap t_tap w_tap col_res w_res * B) i j) ∧
        C.negs = 0 ∧ C.muls = hybridMuls (s + 1) k e ∧
        C.totalOps ≤ hybridPrunedTotalOps (s + 1) k e ∧ C.totalOps ≤ hybridTotalOps (s + 1) k e ∧
        (s = 5 → k + e ≤ 2 → (2 * C.muls) ^ 4 < (orderN 6) ^ 9)) ∧
    ∃ s₀ : ℕ, ∀ s ≥ s₀,
      ∀ (p_tap : Vec5 (s + 1) → Fin k → {p : Vec5 (s + 1) // p ∈ canonDirs (s + 1)})
        (t_tap : Vec5 (s + 1) → Fin k → {t : ZMod 5 // t ≠ 0}) (col_res : Vec5 (s + 1) → Fin e → Vec5 (s + 1)),
      ∃ C : RingCircuit (HybridCircuitIn (s + 1) k e) (Vec5 (s + 1) × Vec5 (s + 1)),
        (∀ {R : Type} [CommRing R] (u v : Vec5 (s + 1) → R) (w_tap : Vec5 (s + 1) → Fin k → R)
           (w_res : Vec5 (s + 1) → Fin e → R) (B : Matrix (Vec5 (s + 1)) (Vec5 (s + 1)) R) (i j : Vec5 (s + 1)),
          C.eval (Sum.elim u (Sum.elim v (Sum.elim (fun ir => w_tap ir.1 ir.2)
            (Sum.elim (fun iq => w_res iq.1 iq.2) (fun xj => B xj.1 xj.2))))) (i, j) =
            (hybridIncidenceMatrix u v p_tap t_tap w_tap col_res w_res * B) i j) ∧
        (2 * C.totalOps) ^ 4 < (orderN (s + 1)) ^ 9 := by sorry
end PaperProofs.Sub225Complexity
namespace PaperProofs.SharedTernaryHorner
open scoped BigOperators
open PaperProofs.HyperplaneIncidence
instance instNeZeroFive : NeZero (5 : ℕ) := ⟨Nat.succ_ne_zero 4⟩
inductive Trit where | neg1 | zero | pos1 deriving DecidableEq, Fintype, Repr
namespace Trit
def toInt : Trit → ℤ | neg1 => -1 | zero => 0 | pos1 => 1
def applyAdd {R : Type*} [AddCommGroup R] : Trit → R → R | neg1, x => -x | zero, _ => 0 | pos1, x => x
end Trit
def nafStep (n : ℤ) : Trit × ℤ :=
  if n % 2 = 0 then (.zero, n / 2) else if n % 4 = 1 then (.pos1, (n - 1) / 2) else (.neg1, (n + 1) / 2)
def nafRecodeAux : ℕ → ℤ → List Trit | 0, _ => [] | k + 1, n => let step := nafStep n; step.1 :: nafRecodeAux k step.2
def nafRecode (fuel : ℕ) (n : ℤ) : List Trit := nafRecodeAux (fuel + 1) n
def nafEval : List Trit → ℤ | [] => 0 | t :: ts => let hi := nafEval ts; t.applyAdd 1 + (hi + hi)
def IsNonAdjacent : List Trit → Prop
  | [] => True | [_] => True | t₁ :: t₂ :: rest => (t₁ = .zero ∨ t₂ = .zero) ∧ IsNonAdjacent (t₂ :: rest)
def pair01 {R : Type*} [AddCommGroup R] (u0 u1 : R) : Fin 9 → R
  | ⟨0, _⟩ => -(u0 + u1) | ⟨1, _⟩ => -u1 | ⟨2, _⟩ => u0 - u1 | ⟨3, _⟩ => -u0 | ⟨4, _⟩ => 0
  | ⟨5, _⟩ => u0 | ⟨6, _⟩ => -(u0 - u1) | ⟨7, _⟩ => u1 | ⟨8, _⟩ => u0 + u1
def hornerFoldTopDown {R : Type*} [AddCommGroup R] (planeSum : ℕ → R) : ℕ → R → R
  | 0, acc => acc | k + 1, acc => hornerFoldTopDown planeSum k ((acc + acc) + planeSum k)
def t5Code (t0 t1 t2 t3 t4 : Trit) : ℤ := t0.toInt + 3 * t1.toInt + 9 * t2.toInt + 27 * t3.toInt + 81 * t4.toInt
def singleTritTable {R : Type*} [AddCommGroup R] (u : R) : Fin 3 → R | ⟨0, _⟩ => -u | ⟨1, _⟩ => 0 | ⟨2, _⟩ => u
def buildT5Table {R : Type*} [AddCommGroup R] (v0 v1 v2 v3 v4 : R) : Fin 243 → R := fun c =>
  pair01 v0 v1 ⟨c.val % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
  pair01 v2 v3 ⟨(c.val / 9) % 9, Nat.mod_lt _ (Nat.zero_lt_succ 8)⟩ +
  singleTritTable v4 ⟨c.val / 81, Nat.div_lt_of_lt_mul c.isLt⟩
def lookupT5 {R : Type*} [AddCommGroup R] (tbl : Fin 243 → R) (code : ℤ) : R :=
  let shifted : ℤ := code + 121
  if 0 ≤ shifted then if h : shifted.toNat < 243 then tbl ⟨shifted.toNat, h⟩ else 0 else 0
def blockCol5 {B : ℕ} (b : Fin B) (c : Fin 5) : Fin (5 * B) :=
  ⟨5 * b.val + c.val, Nat.lt_of_lt_of_le (Nat.mul_succ 5 b.val ▸ Nat.add_lt_add_left c.isLt (5 * b.val)) (Nat.mul_le_mul_left 5 b.isLt)⟩
structure CompiledT5Plan (m B : ℕ) where (numPlanes : ℕ) (codes : Fin m → ℕ → Fin B → ℤ)
def compileT5Plan {m B : ℕ} (fuel : ℕ) (W : Matrix (Fin m) (Fin (5 * B)) ℤ) : CompiledT5Plan m B where
  numPlanes := fuel + 1
  codes := fun i p b => t5Code
    ((nafRecode fuel (W i (blockCol5 b 0))).getD p .zero) ((nafRecode fuel (W i (blockCol5 b 1))).getD p .zero)
    ((nafRecode fuel (W i (blockCol5 b 2))).getD p .zero) ((nafRecode fuel (W i (blockCol5 b 3))).getD p .zero)
    ((nafRecode fuel (W i (blockCol5 b 4))).getD p .zero)
def prepareSharedT5Tables {R : Type*} [AddCommGroup R] {B n : ℕ} (X : Matrix (Fin (5 * B)) (Fin n) R) (j : Fin n) (b : Fin B) : Fin 243 → R :=
  buildT5Table (X (blockCol5 b 0) j) (X (blockCol5 b 1) j) (X (blockCol5 b 2) j) (X (blockCol5 b 3) j) (X (blockCol5 b 4) j)
def hornerT5MatMul {R : Type*} [AddCommGroup R] {m B n : ℕ} (plan : CompiledT5Plan m B) (X : Matrix (Fin (5 * B)) (Fin n) R) : Matrix (Fin m) (Fin n) R :=
  let sharedTables := prepareSharedT5Tables X
  Matrix.of fun i j => hornerFoldTopDown (fun p => ∑ b : Fin B, lookupT5 (sharedTables j b) (plan.codes i p b)) plan.numPlanes 0
theorem nafRecode_existsUnique_and_hamming_le :
    (∀ (fuel : ℕ) (n : ℤ), n.natAbs < 2 ^ fuel →
      (∃! ts : List Trit, ts.length = fuel + 1 ∧ IsNonAdjacent ts ∧ nafEval ts = n) ∧
      (nafRecode fuel n).countP (fun t => t != Trit.zero) ≤ (fuel + 2) / 2) ∧
    Function.Injective (fun t : Trit × Trit × Trit × Trit × Trit => t5Code t.1 t.2.1 t.2.2.1 t.2.2.2.1 t.2.2.2.2) ∧
    (∀ t0 t1 t2 t3 t4 : Trit, 0 ≤ t5Code t0 t1 t2 t3 t4 + 121 ∧ (t5Code t0 t1 t2 t3 t4 + 121).toNat < 243 ∧ 243 < 2 ^ 8) := by sorry
theorem counted_hornerT5_addCircuit_dominates_unshared_and_schoolbook
    (m B n fuel : ℕ) (hB : 1 ≤ B) (W : Matrix (Fin m) (Fin (5 * B)) ℤ) (hW : ∀ i k, (W i k).natAbs < 2 ^ fuel) :
    ∃ C : AddCircuit (Fin (5 * B) × Fin n) (Fin m × Fin n),
      (∀ {R : Type} [AddCommGroup R] (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n),
        C.eval (fun kj => X kj.1 kj.2) (i, j) = hornerT5MatMul (compileT5Plan fuel W) X i j) ∧
      (∀ {R : Type} [CommRing R] (X : Matrix (Fin (5 * B)) (Fin n) R) (i : Fin m) (j : Fin n),
        C.eval (fun kj => X kj.1 kj.2) (i, j) = (W.map (Int.cast : ℤ → R) * X) i j) ∧
      C.adds = 116 * B * n + m * n * ((B - 1) * (fuel + 1) + 2 * fuel) ∧ C.negs = 121 * B * n ∧
      (1 ≤ n → 30 ≤ m * (fuel + 1) → C.adds < m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel)) ∧
      (1 ≤ n → 60 ≤ m * (fuel + 1) → C.adds + C.negs < m * n * ((5 * B - 1) * (fuel + 1) + 2 * fuel)) ∧
      (m = 5 * B → n = 5 * B → fuel = 7 → 16 ≤ B → C.adds < 2 * (5 * B) ^ 3 - (5 * B) ^ 2) ∧
      (m = 5 * B → n = 5 * B → fuel = 7 → 28 ≤ B → C.adds + C.negs < 2 * (5 * B) ^ 3 - (5 * B) ^ 2) := by sorry
theorem signedTernaryTable_addCircuit_minAdds_exact (b : ℕ) (hb : 1 ≤ b) :
    (∃ C : AddCircuit (Fin b) (Fin b → Trit),
      (∀ {R : Type} [AddCommGroup R] (v : Fin b → R) (τ : Fin b → Trit), C.eval v τ = ∑ r : Fin b, (τ r).applyAdd (v r)) ∧
      C.adds = (3 ^ b - 1) / 2 - b ∧ C.negs = (3 ^ b - 1) / 2) ∧
    (∀ {W : Type} (C : AddCircuit (Fin b) W) (sel : (Fin b → Trit) → W),
      (∀ (v : Fin b → ℤ) (τ : Fin b → Trit), C.eval v (sel τ) = ∑ r : Fin b, (τ r).applyAdd (v r)) →
      (3 ^ b - 1) / 2 - b ≤ C.adds) := by sorry
theorem counted_generalBlock_sharedTernaryHorner_subcubic_and_nafSparse_exact :
    (∀ (N F b : ℕ), 1 ≤ N → 1 ≤ b →
      ∀ (W : Matrix (Fin N) (Fin N) ℤ), (∀ i k, (W i k).natAbs < 2 ^ F) →
        let B := (N + b - 1) / b
        ∃ C : AddCircuit (Fin N × Fin N) (Fin N × Fin N),
          (∀ {R : Type} [CommRing R] (X : Matrix (Fin N) (Fin N) R) (i j : Fin N),
            C.eval (fun kj => X kj.1 kj.2) (i, j) = (W.map (Int.cast : ℤ → R) * X) i j) ∧
          C.adds = ((3 ^ b - 1) / 2 - b) * B * N + N * N * ((B - 1) * (F + 1) + 2 * F) ∧
          C.negs = ((3 ^ b - 1) / 2) * B * N ∧
          b * (C.adds + C.negs) ≤ (F + 1) * N ^ 3 + (3 ^ b * (N + b) + 2 * b * F * N) * N) ∧
    (∀ (F M : ℕ), 1 ≤ M → ∃ N₀ : ℕ, ∀ N ≥ N₀,
      ∀ (W : Matrix (Fin N) (Fin N) ℤ), (∀ i k, (W i k).natAbs < 2 ^ F) →
        ∃ C : AddCircuit (Fin N × Fin N) (Fin N × Fin N),
          (∀ {R : Type} [CommRing R] (X : Matrix (Fin N) (Fin N) R) (i j : Fin N),
            C.eval (fun kj => X kj.1 kj.2) (i, j) = (W.map (Int.cast : ℤ → R) * X) i j) ∧
          M * (C.adds + C.negs) < N ^ 3) ∧
    (∀ (m K n F : ℕ) (W : Matrix (Fin m) (Fin K) ℤ), (∀ i k, (W i k).natAbs < 2 ^ F) →
      ∃ C : AddCircuit (Fin K × Fin n) (Fin m × Fin n),
        (∀ {R : Type} [CommRing R] (X : Matrix (Fin K) (Fin n) R) (i : Fin m) (j : Fin n),
          C.eval (fun kj => X kj.1 kj.2) (i, j) = (W.map (Int.cast : ℤ → R) * X) i j) ∧
        C.adds = n * ((∑ i : Fin m, ∑ k : Fin K, (nafRecode F (W i k)).countP (fun t => t != Trit.zero)) + 2 * F * m) ∧ C.negs = 0 ∧
        (2 ≤ F → (∀ i k, (W i k).natAbs = 2 ^ F - 1) →
          (∑ i : Fin m, ∑ k : Fin K, (nafRecode F (W i k)).countP (fun t => t != Trit.zero)) = 2 * m * K ∧
          C.adds = (2 * K + 2 * F) * m * n ∧
          (1 ≤ m → 1 ≤ n → 3 ≤ F → 2 * F + 2 ≤ K * (F - 2) → C.adds + C.negs < (F * K - 1) * m * n))) := by sorry
end PaperProofs.SharedTernaryHorner
end
