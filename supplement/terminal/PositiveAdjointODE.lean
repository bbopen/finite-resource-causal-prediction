import Mathlib

/-!
# Soundness of Positive-Adjoint Uniformization and Continuous-Time Enclosures

Formalizes the finite-resource verification chain for linear continuous-time Metzler systems
(such as ARCH-COMP `Heat3D` and heterogeneous 3D conductive networks):

1. **Nonnegative adjoint matrix powers (`adjMatPow`)**: nonnegativity, monotonicity, and $\ell_1$
   non-expansion under entrywise nonnegative row-substochastic `P`.
2. **Poisson uniformization (`poissonWeight`, `poissonTail`, `poissonWeightMax`)**: normalization,
   exact Cauchy convolution identity, tail monotonicity in `u ≥ 0`, and exact unimodality
   envelope `poissonWeight k u ≤ poissonWeightMax k u_a u_b` on intervals `[u_a, u_b]`.
3. **Uniformized adjoint flow (`uniformizedAdjoint`)**: semigroup law
   `w(t₁ + t₂) = uniformizedAdjoint P μ t₂ (w(t₁))` and box support-function enclosure.
4. **Multi-step directed-rounding induction (`multistep_upper_enclosure`,
   `multistep_lower_enclosure`)**: sound propagation of upward-rounded / downward-rounded vectors
   plus accumulated Poisson truncation residual `r_n`.
5. **Master continuous-time partition theorem (`continuous_partition_upper_enclosure`)**: for any
   branch-and-bound partition covering `[0, μ h]`, the discrete scalar maximum over unimodal
   subinterval bounds soundly encloses `sup_{τ ∈ [0, h]} ⟨w(t_n + τ), x_hi⟩`.
6. **Graph Laplacian & Robin cooling (`graphLaplacian_uniformized_substochastic`)**: any nonnegative
   conductive graph with nonnegative boundary cooling yields an entrywise nonnegative
   row-substochastic matrix `P = I + A / μ` for `μ ≥ max_i (∑_j g i j + b i)`.
-/

namespace PositiveAdjointODE
noncomputable section
open Classical Finset Filter Topology

/-! ## Section 1: Nonnegative transpose matrix powers -/

section AdjointMatrix

/-- Adjoint (transpose) matrix-vector product `(Pᵀ v)_i = ∑ j, P j i * v j`. -/
def adjMatMul {N : ℕ} (P : Fin N → Fin N → ℝ) (v : Fin N → ℝ) (i : Fin N) : ℝ :=
  ∑ j : Fin N, P j i * v j

/-- Iterated `k`-th transpose power `(Pᵀ)^k v`. -/
def adjMatPow {N : ℕ} (P : Fin N → Fin N → ℝ) : ℕ → (Fin N → ℝ) → (Fin N → ℝ)
  | 0, v => v
  | k + 1, v => adjMatMul P (adjMatPow P k v)

lemma adjMatMul_nonneg {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, 0 ≤ v i) :
    ∀ i, 0 ≤ adjMatMul P v i := fun i =>
  Finset.sum_nonneg fun j _ => mul_nonneg (hP j i) (hv j)

lemma adjMatMul_mono {N : ℕ} {P : Fin N → Fin N → ℝ} {v₁ v₂ : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, v₁ i ≤ v₂ i) :
    ∀ i, adjMatMul P v₁ i ≤ adjMatMul P v₂ i := fun i =>
  Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j) (hP j i)

lemma adjMatMul_sum_le {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ}
    (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1) (hv : ∀ j, 0 ≤ v j) :
    ∑ i : Fin N, adjMatMul P v i ≤ ∑ j : Fin N, v j := by
  simp only [adjMatMul]
  rw [Finset.sum_comm]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [← Finset.sum_mul, mul_comm]
  calc
    v j * ∑ i : Fin N, P j i ≤ v j * 1 := mul_le_mul_of_nonneg_left (hrow j) (hv j)
    _ = v j := mul_one _

lemma adjMatMul_add {N : ℕ} (P : Fin N → Fin N → ℝ) (v₁ v₂ : Fin N → ℝ) :
    adjMatMul P (fun i => v₁ i + v₂ i) = fun i => adjMatMul P v₁ i + adjMatMul P v₂ i := by
  ext i
  simp [adjMatMul, mul_add, Finset.sum_add_distrib]

lemma adjMatMul_smul {N : ℕ} (P : Fin N → Fin N → ℝ) (c : ℝ) (v : Fin N → ℝ) :
    adjMatMul P (fun i => c * v i) = fun i => c * adjMatMul P v i := by
  ext i
  simp [adjMatMul, Finset.mul_sum, mul_left_comm]

theorem adjMatPow_nonneg {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, 0 ≤ v i) :
    ∀ k i, 0 ≤ adjMatPow P k v i
  | 0, i => hv i
  | k + 1, i => adjMatMul_nonneg hP (adjMatPow_nonneg hP hv k) i

theorem adjMatPow_mono {N : ℕ} {P : Fin N → Fin N → ℝ} {v₁ v₂ : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hv : ∀ i, v₁ i ≤ v₂ i) :
    ∀ k i, adjMatPow P k v₁ i ≤ adjMatPow P k v₂ i
  | 0, i => hv i
  | k + 1, i => adjMatMul_mono hP (adjMatPow_mono hP hv k) i

theorem adjMatPow_sum_le {N : ℕ} {P : Fin N → Fin N → ℝ} {v : Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1) (hv : ∀ j, 0 ≤ v j) :
    ∀ k, ∑ i : Fin N, adjMatPow P k v i ≤ ∑ j : Fin N, v j
  | 0 => le_rfl
  | k + 1 =>
      (adjMatMul_sum_le hrow (adjMatPow_nonneg hP hv k)).trans (adjMatPow_sum_le hP hrow hv k)

lemma adjMatPow_add_vec {N : ℕ} (P : Fin N → Fin N → ℝ) (v₁ v₂ : Fin N → ℝ) :
    ∀ k, adjMatPow P k (fun i => v₁ i + v₂ i) =
      fun i => adjMatPow P k v₁ i + adjMatPow P k v₂ i
  | 0 => rfl
  | k + 1 => by
      change adjMatMul P (adjMatPow P k (fun i => v₁ i + v₂ i)) = _
      rw [adjMatPow_add_vec P v₁ v₂ k, adjMatMul_add]
      rfl

lemma adjMatPow_smul {N : ℕ} (P : Fin N → Fin N → ℝ) (c : ℝ) (v : Fin N → ℝ) :
    ∀ k, adjMatPow P k (fun i => c * v i) = fun i => c * adjMatPow P k v i
  | 0 => rfl
  | k + 1 => by
      change adjMatMul P (adjMatPow P k (fun i => c * v i)) = _
      rw [adjMatPow_smul P c v k, adjMatMul_smul]
      rfl

lemma adjMatPow_sum_finset {N : ℕ} {ι : Type*} (s : Finset ι) (P : Fin N → Fin N → ℝ)
    (f : ι → Fin N → ℝ) :
    ∀ k i, adjMatPow P k (fun j => ∑ x ∈ s, f x j) i = ∑ x ∈ s, adjMatPow P k (f x) i := by
  induction s using Finset.induction_on with
  | empty =>
      intro k i
      have hzero : ∀ m, adjMatPow P m (fun _ => 0) = fun _ => 0 := by
        intro m
        induction m with
        | zero => rfl
        | succ m hm =>
            change adjMatMul P (adjMatPow P m (fun _ => 0)) = _
            rw [hm]
            ext; simp [adjMatMul]
      simpa using congrArg (fun fn => fn i) (hzero k)
  | insert a s ha ih =>
      intro k i
      have hfun : (fun j => ∑ x ∈ insert a s, f x j) = fun j => f a j + ∑ x ∈ s, f x j := by
        ext j
        exact Finset.sum_insert ha
      rw [hfun, adjMatPow_add_vec]
      dsimp only
      rw [Finset.sum_insert ha, ih k i]

lemma adjMatPow_add {N : ℕ} (P : Fin N → Fin N → ℝ) (m n : ℕ) (v : Fin N → ℝ) :
    adjMatPow P (m + n) v = adjMatPow P m (adjMatPow P n v) := by
  induction m with
  | zero => simp [adjMatPow]
  | succ m ih =>
      rw [Nat.succ_add]
      change adjMatMul P (adjMatPow P (m + n) v) = adjMatMul P (adjMatPow P m (adjMatPow P n v))
      rw [ih]

lemma adjMatPow_tsum {N : ℕ} (P : Fin N → Fin N → ℝ) (f : ℕ → Fin N → ℝ)
    (hf : ∀ i, Summable fun n => f n i) :
    ∀ k i, adjMatPow P k (fun j => ∑' n, f n j) i = ∑' n, adjMatPow P k (f n) i := by
  intro k
  induction k with
  | zero =>
      intro i
      rfl
  | succ k ih =>
      intro i
      change (∑ j : Fin N, P j i * adjMatPow P k (fun m => ∑' n, f n m) j) =
        ∑' n, ∑ j : Fin N, P j i * adjMatPow P k (f n) j
      have hsum_k : ∀ j, Summable fun n => adjMatPow P k (f n) j := by
        clear ih i
        induction k with
        | zero => exact hf
        | succ m ihm =>
            intro j
            change Summable fun n => ∑ l : Fin N, P l j * adjMatPow P m (f n) l
            exact summable_sum fun l _ => (ihm l).mul_left (P l j)
      have h1 : (fun j => P j i * adjMatPow P k (fun m => ∑' n, f n m) j) =
          fun j => ∑' n, P j i * adjMatPow P k (f n) j := by
        ext j
        rw [ih j, tsum_mul_left]
      rw [h1]
      symm
      exact Summable.tsum_finsetSum fun j _ => (hsum_k j).mul_left (P j i)

lemma adjMatPow_abs_le {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (c : Fin N → ℝ) :
    ∀ k i, |adjMatPow P k c i| ≤ adjMatPow P k (fun j => |c j|) i
  | 0, i => le_rfl
  | k + 1, i => by
      change |∑ j, P j i * adjMatPow P k c j| ≤ ∑ j, P j i * adjMatPow P k (fun m => |c m|) j
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      refine Finset.sum_le_sum fun j _ => ?_
      rw [abs_mul, abs_of_nonneg (hP j i)]
      exact mul_le_mul_of_nonneg_left (adjMatPow_abs_le hP c k j) (hP j i)

end AdjointMatrix

/-! ## Section 2: Poisson weights, unimodality, and tail monotonicity -/

section PoissonWeights

/-- Poisson probability weight `p_k(u) = e^{-u} u^k / k!`. -/
def poissonWeight (k : ℕ) (u : ℝ) : ℝ :=
  Real.exp (-u) * u ^ k / (k.factorial : ℝ)

/-- Truncated Poisson tail remainder `τ_K(u) = 1 - ∑_{k=0}^K p_k(u)`. -/
def poissonTail (K : ℕ) (u : ℝ) : ℝ :=
  1 - ∑ k ∈ Finset.range (K + 1), poissonWeight k u

/-- Exact unimodal pointwise upper envelope of `u ↦ poissonWeight k u` on `[u_a, u_b]`. -/
def poissonWeightMax (k : ℕ) (u_a u_b : ℝ) : ℝ :=
  if (k : ℝ) ≤ u_a then poissonWeight k u_a
  else if u_b ≤ (k : ℝ) then poissonWeight k u_b
  else poissonWeight k (k : ℝ)

theorem poissonWeight_nonneg {k : ℕ} {u : ℝ} (hu : 0 ≤ u) :
    0 ≤ poissonWeight k u := by
  unfold poissonWeight
  exact div_nonneg (mul_nonneg (Real.exp_pos (-u)).le (pow_nonneg hu k)) (Nat.cast_nonneg _)

lemma poissonWeight_summable (u : ℝ) : Summable fun k => poissonWeight k u := by
  have h : Summable fun k : ℕ => u ^ k / (k.factorial : ℝ) :=
    Real.summable_pow_div_factorial u
  have h2 := h.mul_left (Real.exp (-u))
  simpa [poissonWeight, mul_div_assoc] using h2

theorem poissonWeight_tsum_eq_one (u : ℝ) :
    (∑' k : ℕ, poissonWeight k u) = 1 := by
  have hpow : (∑' k : ℕ, u ^ k / (k.factorial : ℝ)) = Real.exp u := by
    rw [Real.exp_eq_exp_ℝ, NormedSpace.exp_eq_tsum ℝ]
    refine tsum_congr fun k => ?_
    rw [smul_eq_mul, inv_mul_eq_div]
  have h1 : (∑' k : ℕ, poissonWeight k u) =
      Real.exp (-u) * ∑' k : ℕ, u ^ k / (k.factorial : ℝ) := by
    rw [← tsum_mul_left]
    refine tsum_congr fun k => ?_
    simp [poissonWeight, mul_div_assoc]
  rw [h1, hpow, ← Real.exp_add, neg_add_cancel, Real.exp_zero]

lemma poissonWeight_cauchy_eq (k : ℕ) (u₁ u₂ : ℝ) :
    ∑ m ∈ Finset.range (k + 1), poissonWeight m u₁ * poissonWeight (k - m) u₂ =
      poissonWeight k (u₁ + u₂) := by
  have hfac : (k.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero k)
  apply mul_right_cancel₀ hfac
  rw [Finset.sum_mul]
  have hlhs :
      ∑ m ∈ Finset.range (k + 1),
        poissonWeight m u₁ * poissonWeight (k - m) u₂ * (k.factorial : ℝ) =
      Real.exp (-(u₁ + u₂)) *
        ∑ m ∈ Finset.range (k + 1), u₁ ^ m * u₂ ^ (k - m) * (k.choose m : ℝ) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m hm => ?_
    have hmk : m ≤ k := Nat.lt_succ_iff.mp (Finset.mem_range.mp hm)
    have hm_ne : (m.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero m)
    have hkm_ne : ((k - m).factorial : ℝ) ≠ 0 :=
      Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero (k - m))
    have hchoose : (k.factorial : ℝ) / ((m.factorial : ℝ) * ((k - m).factorial : ℝ)) =
        (k.choose m : ℝ) := by
      rw [div_eq_iff (mul_ne_zero hm_ne hkm_ne)]
      have hnat : k.choose m * (m.factorial * (k - m).factorial) = k.factorial := by
        rw [← mul_assoc]
        exact Nat.choose_mul_factorial_mul_factorial hmk
      exact_mod_cast hnat.symm
    have hexp : Real.exp (-u₁) * Real.exp (-u₂) = Real.exp (-(u₁ + u₂)) := by
      rw [← Real.exp_add]
      ring_nf
    calc
      poissonWeight m u₁ * poissonWeight (k - m) u₂ * (k.factorial : ℝ)
          = (Real.exp (-u₁) * Real.exp (-u₂)) * (u₁ ^ m * u₂ ^ (k - m)) *
              ((k.factorial : ℝ) / ((m.factorial : ℝ) * ((k - m).factorial : ℝ))) := by
              unfold poissonWeight; ring
      _ = Real.exp (-(u₁ + u₂)) * (u₁ ^ m * u₂ ^ (k - m) * (k.choose m : ℝ)) := by
              rw [hexp, hchoose]; ring
  rw [hlhs, ← add_pow u₁ u₂ k, poissonWeight, div_mul_cancel₀ _ hfac]

theorem poissonTail_nonneg {K : ℕ} {u : ℝ} (hu : 0 ≤ u) :
    0 ≤ poissonTail K u := by
  unfold poissonTail
  have hle : ∑ k ∈ Finset.range (K + 1), poissonWeight k u ≤ ∑' k : ℕ, poissonWeight k u :=
    Summable.sum_le_tsum (Finset.range (K + 1)) (fun k _ => poissonWeight_nonneg hu)
      (poissonWeight_summable u)
  rw [poissonWeight_tsum_eq_one] at hle
  linarith

lemma poissonWeight_hasDerivAt_zero (u : ℝ) :
    HasDerivAt (fun x => poissonWeight 0 x) (-poissonWeight 0 u) u := by
  have h : (fun x : ℝ => poissonWeight 0 x) = fun x => Real.exp (-x) := by
    ext x; simp [poissonWeight]
  rw [h]
  simpa [poissonWeight] using (hasDerivAt_neg u).exp

lemma poissonWeight_hasDerivAt_succ (k : ℕ) (u : ℝ) :
    HasDerivAt (fun x => poissonWeight (k + 1) x)
      (poissonWeight k u - poissonWeight (k + 1) u) u := by
  have hmul : HasDerivAt (fun x : ℝ => Real.exp (-x) * x ^ (k + 1))
      ((-Real.exp (-u)) * u ^ (k + 1) + Real.exp (-u) * (((k + 1 : ℕ) : ℝ) * u ^ k)) u := by
    have h1 : HasDerivAt (fun x : ℝ => Real.exp (-x)) (-Real.exp (-u)) u := by
      simpa using (hasDerivAt_neg u).exp
    have h2 : HasDerivAt (fun x : ℝ => x ^ (k + 1)) (((k + 1 : ℕ) : ℝ) * u ^ k) u := by
      simpa using hasDerivAt_pow (k + 1) u
    convert h1.mul h2 using 1
  have hdiv : HasDerivAt (fun x : ℝ => Real.exp (-x) * x ^ (k + 1) / ((k + 1).factorial : ℝ))
      (((-Real.exp (-u)) * u ^ (k + 1) + Real.exp (-u) * (((k + 1 : ℕ) : ℝ) * u ^ k)) /
        ((k + 1).factorial : ℝ)) u :=
    hmul.div_const _
  refine hdiv.congr_deriv ?_
  have hk1 : ((k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  have hkf : (k.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero k)
  have hfac : ((k + 1).factorial : ℝ) = ((k + 1 : ℕ) : ℝ) * (k.factorial : ℝ) := by
    exact_mod_cast Nat.factorial_succ k
  rw [hfac]
  unfold poissonWeight
  rw [hfac]
  field_simp [hk1, hkf]
  ring

lemma poissonPrefix_hasDerivAt (K : ℕ) (u : ℝ) :
    HasDerivAt (fun x => ∑ k ∈ Finset.range (K + 1), poissonWeight k x)
      (-poissonWeight K u) u := by
  induction K with
  | zero =>
      simpa using poissonWeight_hasDerivAt_zero u
  | succ K ih =>
      have hfn : (fun x => ∑ k ∈ Finset.range (K + 2), poissonWeight k x) =
          fun x => (∑ k ∈ Finset.range (K + 1), poissonWeight k x) + poissonWeight (K + 1) x := by
        ext x; exact Finset.sum_range_succ _ _
      rw [hfn]
      convert ih.add (poissonWeight_hasDerivAt_succ K u) using 1
      ring

theorem poissonTail_hasDerivAt (K : ℕ) (u : ℝ) :
    HasDerivAt (poissonTail K) (poissonWeight K u) u := by
  have h : poissonTail K = fun x => 1 - ∑ k ∈ Finset.range (K + 1), poissonWeight k x := rfl
  rw [h]
  convert (hasDerivAt_const u (1 : ℝ)).sub (poissonPrefix_hasDerivAt K u) using 1
  ring

theorem poissonTail_mono {K : ℕ} {u₁ u₂ : ℝ} (hu₁ : 0 ≤ u₁) (h12 : u₁ ≤ u₂) :
    poissonTail K u₁ ≤ poissonTail K u₂ := by
  have hmono : MonotoneOn (poissonTail K) (Set.Ici 0) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici 0)
    · exact fun x _ => (poissonTail_hasDerivAt K x).continuousAt.continuousWithinAt
    · intro x _
      exact (poissonTail_hasDerivAt K x).hasDerivWithinAt
    · intro x hx
      have hx0 : 0 ≤ x := le_of_lt (by simpa [interior_Ici] using hx)
      exact poissonWeight_nonneg hx0
  exact hmono hu₁ (hu₁.trans h12) h12

lemma poissonWeight_succ_diff {m : ℕ} {x : ℝ} :
    poissonWeight m x - poissonWeight (m + 1) x =
      Real.exp (-x) * x ^ m / ((m + 1).factorial : ℝ) * (((m + 1 : ℕ) : ℝ) - x) := by
  have hk1 : ((m + 1 : ℕ) : ℝ) ≠ 0 := by positivity
  have hkf : (m.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero m)
  rw [poissonWeight, poissonWeight, Nat.factorial_succ, Nat.cast_mul]
  field_simp [hk1, hkf]
  ring

theorem poissonWeight_le_unimodalMax {k : ℕ} {u_a u u_b : ℝ}
    (hua : 0 ≤ u_a) (h1 : u_a ≤ u) (h2 : u ≤ u_b) :
    poissonWeight k u ≤ poissonWeightMax k u_a u_b := by
  unfold poissonWeightMax
  have hcont : Continuous fun x : ℝ => poissonWeight k x := by
    unfold poissonWeight; continuity
  cases k with
  | zero =>
      have hk_le : ((0 : ℕ) : ℝ) ≤ u_a := by simpa using hua
      simp only [hk_le, ↓reduceIte]
      have hant : AntitoneOn (poissonWeight 0) (Set.Ici 0) := by
        apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0) hcont.continuousOn
        · intro x _; exact (poissonWeight_hasDerivAt_zero x).hasDerivWithinAt
        · intro x hx
          have hx0 : 0 ≤ x := le_of_lt (by simpa [interior_Ici] using hx)
          exact neg_nonpos.mpr (poissonWeight_nonneg hx0)
      exact hant hua (hua.trans h1) h1
  | succ m =>
      set kf : ℝ := ((m + 1 : ℕ) : ℝ)
      have hkf_pos : 0 < kf := by positivity
      have hmono_left : MonotoneOn (poissonWeight (m + 1)) (Set.Icc 0 kf) := by
        apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 kf) hcont.continuousOn
        · intro x _; exact (poissonWeight_hasDerivAt_succ m x).hasDerivWithinAt
        · intro x hx
          have hx' : x ∈ Set.Ioo (0 : ℝ) kf := by simpa [interior_Icc] using hx
          rw [poissonWeight_succ_diff]
          exact mul_nonneg
            (div_nonneg (mul_nonneg (Real.exp_pos (-x)).le (pow_nonneg hx'.1.le m)) (Nat.cast_nonneg _))
            (sub_nonneg.mpr hx'.2.le)
      have hant_right : AntitoneOn (poissonWeight (m + 1)) (Set.Ici kf) := by
        apply antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici kf) hcont.continuousOn
        · intro x _; exact (poissonWeight_hasDerivAt_succ m x).hasDerivWithinAt
        · intro x hx
          have hx' : kf < x := by simpa [interior_Ici] using hx
          rw [poissonWeight_succ_diff]
          exact mul_nonpos_of_nonneg_of_nonpos
            (div_nonneg (mul_nonneg (Real.exp_pos (-x)).le (pow_nonneg (hkf_pos.le.trans hx'.le) m)) (Nat.cast_nonneg _))
            (sub_nonpos.mpr hx'.le)
      split_ifs with hka hbk
      · exact hant_right hka (hka.trans h1) h1
      · exact hmono_left ⟨hua.trans h1, h2.trans hbk⟩ ⟨hua.trans (h1.trans h2), hbk⟩ h2
      · rcases le_total u kf with huk | hku
        · exact hmono_left ⟨hua.trans h1, huk⟩ ⟨hkf_pos.le, le_rfl⟩ huk
        · exact hant_right (Set.mem_Ici.mpr le_rfl) hku hku

end PoissonWeights

/-! ## Section 3: Exact uniformized adjoint flow & box observable enclosure -/

section UniformizedAdjoint

/-- Exact continuous-time adjoint state `w(t) = exp(t Aᵀ) c = ∑' k, p_k(μ t) (Pᵀ)^k c`. -/
def uniformizedAdjoint {N : ℕ} (P : Fin N → Fin N → ℝ) (μ t : ℝ) (c : Fin N → ℝ)
    (i : Fin N) : ℝ :=
  ∑' k : ℕ, poissonWeight k (μ * t) * adjMatPow P k c i

private lemma adjMatPow_abs_le_l1 {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    (c : Fin N → ℝ) (k : ℕ) (i : Fin N) :
    |adjMatPow P k c i| ≤ ∑ j : Fin N, |c j| := by
  refine (adjMatPow_abs_le hP c k i).trans ?_
  have hsingle : adjMatPow P k (fun j => |c j|) i ≤
      ∑ l : Fin N, adjMatPow P k (fun j => |c j|) l :=
    Finset.single_le_sum (fun l _ => adjMatPow_nonneg hP (fun j => abs_nonneg (c j)) k l)
      (Finset.mem_univ i)
  exact hsingle.trans (adjMatPow_sum_le hP hrow (fun j => abs_nonneg (c j)) k)

lemma uniformizedAdjoint_summable {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    (μ t : ℝ) (hμ : 0 ≤ μ) (ht : 0 ≤ t) (c : Fin N → ℝ) (i : Fin N) :
    Summable fun k : ℕ => poissonWeight k (μ * t) * adjMatPow P k c i := by
  set C : ℝ := ∑ j : Fin N, |c j|
  have hnorm_bound : ∀ k, ‖poissonWeight k (μ * t) * adjMatPow P k c i‖ ≤
      C * poissonWeight k (μ * t) := by
    intro k
    have hp := poissonWeight_nonneg (k := k) (mul_nonneg hμ ht)
    have hpow_le : |adjMatPow P k c i| ≤ C := adjMatPow_abs_le_l1 hP hrow c k i
    rw [norm_mul, Real.norm_of_nonneg hp, Real.norm_eq_abs, mul_comm]
    exact mul_le_mul_of_nonneg_right hpow_le hp
  exact Summable.of_nonneg_of_le (fun _ => norm_nonneg _) hnorm_bound
    ((poissonWeight_summable (μ * t)).mul_left C) |>.of_norm

theorem uniformizedAdjoint_nonneg {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) {μ t : ℝ} (hμ : 0 ≤ μ) (ht : 0 ≤ t)
    {c : Fin N → ℝ} (hc : ∀ i, 0 ≤ c i) :
    ∀ i, 0 ≤ uniformizedAdjoint P μ t c i := fun i =>
  tsum_nonneg fun k => mul_nonneg (poissonWeight_nonneg (mul_nonneg hμ ht)) (adjMatPow_nonneg hP hc k i)

lemma uniformizedAdjoint_mono {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t : ℝ} (hμ : 0 ≤ μ) (ht : 0 ≤ t) {c₁ c₂ : Fin N → ℝ} (hc : ∀ i, c₁ i ≤ c₂ i) :
    ∀ i, uniformizedAdjoint P μ t c₁ i ≤ uniformizedAdjoint P μ t c₂ i := fun i =>
  Summable.tsum_le_tsum
    (fun k => mul_le_mul_of_nonneg_left (adjMatPow_mono hP hc k i)
      (poissonWeight_nonneg (mul_nonneg hμ ht)))
    (uniformizedAdjoint_summable hP hrow μ t hμ ht c₁ i)
    (uniformizedAdjoint_summable hP hrow μ t hμ ht c₂ i)

theorem uniformizedAdjoint_sum_le {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t : ℝ} (hμ : 0 ≤ μ) (ht : 0 ≤ t) {c : Fin N → ℝ} (hc : ∀ i, 0 ≤ c i) :
    ∑ i : Fin N, uniformizedAdjoint P μ t c i ≤ ∑ i : Fin N, c i := by
  unfold uniformizedAdjoint
  rw [← Summable.tsum_finsetSum (fun i _ => uniformizedAdjoint_summable hP hrow μ t hμ ht c i)]
  have hterm : ∀ k : ℕ,
      (∑ i : Fin N, poissonWeight k (μ * t) * adjMatPow P k c i) ≤
        poissonWeight k (μ * t) * ∑ i : Fin N, c i := by
    intro k
    rw [← Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left (adjMatPow_sum_le hP hrow hc k)
      (poissonWeight_nonneg (mul_nonneg hμ ht))
  have hs_rhs : Summable fun k : ℕ => poissonWeight k (μ * t) * ∑ i : Fin N, c i :=
    (poissonWeight_summable (μ * t)).mul_right _
  have hs_lhs : Summable fun k : ℕ => ∑ i : Fin N, poissonWeight k (μ * t) * adjMatPow P k c i :=
    summable_sum fun i _ => uniformizedAdjoint_summable hP hrow μ t hμ ht c i
  calc
    ∑' k : ℕ, ∑ i : Fin N, poissonWeight k (μ * t) * adjMatPow P k c i
        ≤ ∑' k : ℕ, poissonWeight k (μ * t) * ∑ i : Fin N, c i :=
          Summable.tsum_le_tsum hterm hs_lhs hs_rhs
    _ = (∑' k : ℕ, poissonWeight k (μ * t)) * ∑ i : Fin N, c i := tsum_mul_right
    _ = ∑ i : Fin N, c i := by rw [poissonWeight_tsum_eq_one, one_mul]

lemma poissonWeight_prod_summable (u₁ u₂ C : ℝ) (hu₁ : 0 ≤ u₁) (hu₂ : 0 ≤ u₂) (hC : 0 ≤ C) :
    Summable fun p : ℕ × ℕ => poissonWeight p.1 u₂ * (C * poissonWeight p.2 u₁) :=
  (poissonWeight_summable u₂).mul_of_nonneg
    ((poissonWeight_summable u₁).mul_left C)
    (fun _ => poissonWeight_nonneg hu₂)
    (fun _ => mul_nonneg hC (poissonWeight_nonneg hu₁))

/-- Exact semigroup property `uniformizedAdjoint P μ (t₁ + t₂) c = uniformizedAdjoint P μ t₂ (uniformizedAdjoint P μ t₁ c)`. -/
theorem uniformizedAdjoint_semigroup {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t₁ t₂ : ℝ} (hμ : 0 ≤ μ) (ht₁ : 0 ≤ t₁) (ht₂ : 0 ≤ t₂) (c : Fin N → ℝ) :
    uniformizedAdjoint P μ (t₁ + t₂) c =
      uniformizedAdjoint P μ t₂ (uniformizedAdjoint P μ t₁ c) := by
  ext i
  have hf_sum : ∀ j : Fin N, Summable fun n : ℕ => poissonWeight n (μ * t₁) * adjMatPow P n c j :=
    fun j => uniformizedAdjoint_summable hP hrow μ t₁ hμ ht₁ c j
  have hp_pow : ∀ m : ℕ,
      adjMatPow P m (uniformizedAdjoint P μ t₁ c) i =
        ∑' n : ℕ, poissonWeight n (μ * t₁) * adjMatPow P (m + n) c i := by
    intro m
    have heq := adjMatPow_tsum P (fun n j => poissonWeight n (μ * t₁) * adjMatPow P n c j) hf_sum m i
    change adjMatPow P m (uniformizedAdjoint P μ t₁ c) i = _ at heq
    rw [heq]
    refine tsum_congr fun n => ?_
    rw [adjMatPow_smul, adjMatPow_add]
  have hrhs_expand :
      uniformizedAdjoint P μ t₂ (uniformizedAdjoint P μ t₁ c) i =
        ∑' m : ℕ, ∑' n : ℕ,
          (poissonWeight m (μ * t₂) * poissonWeight n (μ * t₁)) * adjMatPow P (m + n) c i := by
    change ∑' m : ℕ, poissonWeight m (μ * t₂) * adjMatPow P m (uniformizedAdjoint P μ t₁ c) i = _
    refine tsum_congr fun m => ?_
    rw [hp_pow m, ← tsum_mul_left]
    refine tsum_congr fun n => ?_
    ring
  rw [hrhs_expand]
  set C : ℝ := ∑ j : Fin N, |c j|
  have hC_nn : 0 ≤ C := Finset.sum_nonneg fun j _ => abs_nonneg _
  have hprod_sum : Summable fun p : ℕ × ℕ =>
      (poissonWeight p.1 (μ * t₂) * poissonWeight p.2 (μ * t₁)) * adjMatPow P (p.1 + p.2) c i := by
    have hnorm : Summable fun p : ℕ × ℕ =>
        poissonWeight p.1 (μ * t₂) * (C * poissonWeight p.2 (μ * t₁)) :=
      poissonWeight_prod_summable (μ * t₁) (μ * t₂) C
        (mul_nonneg hμ ht₁) (mul_nonneg hμ ht₂) hC_nn
    refine Summable.of_norm_bounded hnorm fun ⟨m, n⟩ => ?_
    have hm_nn := poissonWeight_nonneg (k := m) (mul_nonneg hμ ht₂)
    have hn_nn := poissonWeight_nonneg (k := n) (mul_nonneg hμ ht₁)
    have hpow_le : |adjMatPow P (m + n) c i| ≤ C := adjMatPow_abs_le_l1 hP hrow c (m + n) i
    rw [norm_mul, norm_mul, Real.norm_of_nonneg hm_nn, Real.norm_of_nonneg hn_nn,
      Real.norm_eq_abs]
    calc
      poissonWeight m (μ * t₂) * poissonWeight n (μ * t₁) * |adjMatPow P (m + n) c i|
          ≤ poissonWeight m (μ * t₂) * poissonWeight n (μ * t₁) * C :=
            mul_le_mul_of_nonneg_left hpow_le (mul_nonneg hm_nn hn_nn)
      _ = poissonWeight m (μ * t₂) * (C * poissonWeight n (μ * t₁)) := by ring
  rw [← hprod_sum.tsum_prod]
  -- Group `ℕ × ℕ` by antidiagonal `m + n = k`
  let e : (Σ k : ℕ, {p : ℕ × ℕ // p.1 + p.2 = k}) ≃ ℕ × ℕ :=
    ⟨fun x => x.2.1, fun p => ⟨p.1 + p.2, p, rfl⟩, fun ⟨k, ⟨p, hp⟩⟩ => by subst hp; rfl, fun _ => rfl⟩
  rw [← e.tsum_eq]
  have hsum_sigma :
      Summable (fun x : Σ k : ℕ, {p : ℕ × ℕ // p.1 + p.2 = k} =>
        (poissonWeight x.2.1.1 (μ * t₂) * poissonWeight x.2.1.2 (μ * t₁)) *
          adjMatPow P (x.2.1.1 + x.2.1.2) c i) :=
    (e.summable_iff).mpr hprod_sum
  have htsum_sig :
      (∑' x : Σ k : ℕ, {p : ℕ × ℕ // p.1 + p.2 = k},
        (poissonWeight (e x).1 (μ * t₂) * poissonWeight (e x).2 (μ * t₁)) *
          adjMatPow P ((e x).1 + (e x).2) c i) =
      ∑' k : ℕ, ∑' p : {p : ℕ × ℕ // p.1 + p.2 = k},
        (poissonWeight p.1.1 (μ * t₂) * poissonWeight p.1.2 (μ * t₁)) *
          adjMatPow P (p.1.1 + p.1.2) c i :=
    hsum_sigma.tsum_sigma
  rw [htsum_sig]
  unfold uniformizedAdjoint
  refine tsum_congr fun k => ?_
  have hfin :
      (∑' p : {p : ℕ × ℕ // p.1 + p.2 = k},
        (poissonWeight p.1.1 (μ * t₂) * poissonWeight p.1.2 (μ * t₁)) * adjMatPow P (p.1.1 + p.1.2) c i) =
      ∑ m ∈ Finset.range (k + 1),
        (poissonWeight m (μ * t₂) * poissonWeight (k - m) (μ * t₁)) * adjMatPow P k c i := by
    let e2 : Finset.range (k + 1) ≃ {p : ℕ × ℕ // p.1 + p.2 = k} :=
      ⟨fun m => ⟨(m.1, k - m.1), by have hm := Finset.mem_range.mp m.2; omega⟩,
       fun x => ⟨x.1.1, Finset.mem_range.mpr (by have := x.2; omega)⟩,
       fun ⟨m, hm⟩ => rfl,
       fun ⟨⟨a, b⟩, h⟩ => by
         have hab : a + b = k := h
         exact Subtype.ext (Prod.ext rfl (by dsimp; omega))⟩
    rw [← e2.tsum_eq, tsum_fintype]
    have hcongr :
        (∑ m : Finset.range (k + 1),
          (poissonWeight (e2 m).1.1 (μ * t₂) * poissonWeight (e2 m).1.2 (μ * t₁)) *
            adjMatPow P ((e2 m).1.1 + (e2 m).1.2) c i) =
        ∑ m : Finset.range (k + 1),
          (poissonWeight m.1 (μ * t₂) * poissonWeight (k - m.1) (μ * t₁)) * adjMatPow P k c i := by
      refine Finset.sum_congr rfl fun m _ => ?_
      have hm : m.1 + (k - m.1) = k := (e2 m).2
      dsimp [e2]
      rw [hm]
    rw [hcongr, ← Finset.sum_coe_sort (Finset.range (k + 1))]
  rw [hfin, ← Finset.sum_mul, poissonWeight_cauchy_eq, ← mul_add, add_comm t₂ t₁]

lemma uniformizedAdjoint_add {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t : ℝ} (hμ : 0 ≤ μ) (ht : 0 ≤ t) (c₁ c₂ : Fin N → ℝ) (i : Fin N) :
    uniformizedAdjoint P μ t (fun j => c₁ j + c₂ j) i =
      uniformizedAdjoint P μ t c₁ i + uniformizedAdjoint P μ t c₂ i := by
  unfold uniformizedAdjoint
  have hterm : ∀ k : ℕ,
      poissonWeight k (μ * t) * adjMatPow P k (fun j => c₁ j + c₂ j) i =
        poissonWeight k (μ * t) * adjMatPow P k c₁ i +
          poissonWeight k (μ * t) * adjMatPow P k c₂ i := by
    intro k; rw [adjMatPow_add_vec]; ring
  simp_rw [hterm]
  exact Summable.tsum_add
    (uniformizedAdjoint_summable hP hrow μ t hμ ht c₁ i)
    (uniformizedAdjoint_summable hP hrow μ t hμ ht c₂ i)

/-- Monotonicity over box uncertainty `x_lo ≤ x ≤ x_hi`: when `w ≥ 0`, exact inner product `⟨w, x⟩`
is enclosed by `⟨w, x_lo⟩` and `⟨w, x_hi⟩`. -/
theorem box_observable_enclosure {N : ℕ} {w x_lo x x_hi : Fin N → ℝ}
    (hw : ∀ i, 0 ≤ w i) (hlo : ∀ i, x_lo i ≤ x i) (hhi : ∀ i, x i ≤ x_hi i) :
    (∑ i : Fin N, w i * x_lo i) ≤ (∑ i : Fin N, w i * x i) ∧
      (∑ i : Fin N, w i * x i) ≤ (∑ i : Fin N, w i * x_hi i) :=
  ⟨Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hlo i) (hw i),
   Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hhi i) (hw i)⟩

end UniformizedAdjoint

/-! ## Section 4: Multi-step directed-rounding induction & continuous partition enclosure -/

section EnclosureInduction

/-- Exact truncated Poisson operator `∑_{k=0}^K p_k(u) (Pᵀ)^k w`. -/
def truncPoissonAdjoint {N : ℕ} (P : Fin N → Fin N → ℝ) (u : ℝ) (K : ℕ) (w : Fin N → ℝ)
    (i : Fin N) : ℝ :=
  ∑ k ∈ Finset.range (K + 1), poissonWeight k u * adjMatPow P k w i

lemma tsum_tail_finset_sum_le {N : ℕ} (f : ℕ → Fin N → ℝ) (g : ℕ → ℝ) (K : ℕ)
    (hf : ∀ i, Summable fun k => f k i)
    (hg : Summable g)
    (hle : ∀ k, (∑ i : Fin N, f k i) ≤ g k) :
    (∑ i : Fin N, ((∑' k : ℕ, f k i) - ∑ k ∈ Finset.range (K + 1), f k i)) ≤
      ∑' k : ℕ, g (k + (K + 1)) := by
  have hdiff : ∀ i, (∑' k : ℕ, f k i) - ∑ k ∈ Finset.range (K + 1), f k i =
      ∑' k : ℕ, f (k + (K + 1)) i := fun i =>
    sub_eq_of_eq_add' (Summable.sum_add_tsum_nat_add (K + 1) (hf i)).symm
  have hshift : ∀ i, Summable fun k => f (k + (K + 1)) i :=
    fun i => (summable_nat_add_iff (K + 1)).mpr (hf i)
  calc
    ∑ i : Fin N, ((∑' k : ℕ, f k i) - ∑ k ∈ Finset.range (K + 1), f k i)
        = ∑ i : Fin N, ∑' k : ℕ, f (k + (K + 1)) i := Finset.sum_congr rfl fun i _ => hdiff i
    _ = ∑' k : ℕ, ∑ i : Fin N, f (k + (K + 1)) i :=
          (Summable.tsum_finsetSum fun i _ => hshift i).symm
    _ ≤ ∑' k : ℕ, g (k + (K + 1)) :=
          Summable.tsum_le_tsum (fun k => hle (k + (K + 1)))
            (summable_sum fun i _ => hshift i)
            ((summable_nat_add_iff (K + 1)).mpr hg)

lemma uniformizedAdjoint_sub_trunc_nonneg_sum_le {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ τ : ℝ} (hμ : 0 ≤ μ) (hτ : 0 ≤ τ) (K : ℕ) {w : Fin N → ℝ} (hw : ∀ i, 0 ≤ w i) :
    (∀ i, 0 ≤ uniformizedAdjoint P μ τ w i - truncPoissonAdjoint P (μ * τ) K w i) ∧
      (∑ i : Fin N, (uniformizedAdjoint P μ τ w i - truncPoissonAdjoint P (μ * τ) K w i)) ≤
        (∑ i : Fin N, w i) * poissonTail K (μ * τ) := by
  have hs := fun i => uniformizedAdjoint_summable hP hrow μ τ hμ hτ w i
  refine ⟨fun i => ?_, ?_⟩
  · have hdiff : uniformizedAdjoint P μ τ w i - truncPoissonAdjoint P (μ * τ) K w i =
        ∑' k : ℕ, poissonWeight (k + (K + 1)) (μ * τ) * adjMatPow P (k + (K + 1)) w i :=
      sub_eq_of_eq_add' (Summable.sum_add_tsum_nat_add (K + 1) (hs i)).symm
    rw [hdiff]
    exact tsum_nonneg fun k =>
      mul_nonneg (poissonWeight_nonneg (mul_nonneg hμ hτ)) (adjMatPow_nonneg hP hw _ i)
  · have hstep := tsum_tail_finset_sum_le
      (fun k i => poissonWeight k (μ * τ) * adjMatPow P k w i)
      (fun k => poissonWeight k (μ * τ) * ∑ i : Fin N, w i)
      K hs ((poissonWeight_summable (μ * τ)).mul_right _)
      (fun k => by
        rw [← Finset.mul_sum]
        exact mul_le_mul_of_nonneg_left (adjMatPow_sum_le hP hrow hw k)
          (poissonWeight_nonneg (mul_nonneg hμ hτ)))
    refine hstep.trans_eq ?_
    rw [tsum_mul_right, mul_comm]
    congr 1
    have hps := (Summable.sum_add_tsum_nat_add (K + 1) (poissonWeight_summable (μ * τ))).trans
      (poissonWeight_tsum_eq_one (μ * τ))
    exact eq_sub_of_add_eq' hps

lemma uniformizedAdjoint_zero {N : ℕ} (P : Fin N → Fin N → ℝ) (μ : ℝ) (c : Fin N → ℝ)
    (i : Fin N) :
    uniformizedAdjoint P μ 0 c i = c i := by
  unfold uniformizedAdjoint
  have hzero : (fun k : ℕ => poissonWeight k (μ * 0) * adjMatPow P k c i) =
      fun k => if k = 0 then c i else 0 := by
    ext k
    cases k with
    | zero => simp [poissonWeight, adjMatPow]
    | succ m => simp [poissonWeight]
  rw [hzero, tsum_ite_eq]

private lemma uniformizedAdjoint_step_upper_decomp {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t τ : ℝ} (hμ : 0 ≤ μ) (ht : 0 ≤ t) (hτ : 0 ≤ τ) (K : ℕ)
    {c w_hat η : Fin N → ℝ} (hbound : ∀ i, uniformizedAdjoint P μ t c i ≤ w_hat i + η i)
    (i : Fin N) :
    uniformizedAdjoint P μ (t + τ) c i ≤
      truncPoissonAdjoint P (μ * τ) K w_hat i +
        (uniformizedAdjoint P μ τ w_hat i - truncPoissonAdjoint P (μ * τ) K w_hat i) +
        uniformizedAdjoint P μ τ η i := by
  rw [uniformizedAdjoint_semigroup hP hrow hμ ht hτ c]
  have hmono := uniformizedAdjoint_mono hP hrow hμ hτ hbound i
  rw [uniformizedAdjoint_add hP hrow hμ hτ w_hat η i] at hmono
  linarith

/-- Multi-step upward directed-rounding induction: if `ŵ_n` bounds each truncated step from above
and `r_n` accumulates the Poisson tail mass bound `‖ŵ_n‖₁ * τ_K(μ h)`, then `w(n h) ≤ ŵ_n + η_n`
with `η_n ≥ 0` and `∑ η_n ≤ r_n`. -/
theorem multistep_upper_enclosure {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ h : ℝ} (hμ : 0 ≤ μ) (hh : 0 ≤ h) (K : ℕ) {c : Fin N → ℝ}
    (w_hi : ℕ → Fin N → ℝ) (r : ℕ → ℝ)
    (hw_nn : ∀ n i, 0 ≤ w_hi n i)
    (hw0 : ∀ i, c i ≤ w_hi 0 i)
    (hr0 : 0 ≤ r 0)
    (hstep_w : ∀ n i, truncPoissonAdjoint P (μ * h) K (w_hi n) i ≤ w_hi (n + 1) i)
    (hstep_r : ∀ n, r n + (∑ i : Fin N, w_hi n i) * poissonTail K (μ * h) ≤ r (n + 1)) :
    ∀ n : ℕ, ∃ η : Fin N → ℝ,
      (∀ i, 0 ≤ η i) ∧
      (∑ i : Fin N, η i ≤ r n) ∧
      (∀ i, uniformizedAdjoint P μ (n * h) c i ≤ w_hi n i + η i) := by
  intro n
  induction n with
  | zero =>
      refine ⟨fun _ => 0, fun _ => le_rfl, by simpa using hr0, fun i => ?_⟩
      have h0 : uniformizedAdjoint P μ (((0 : ℕ) : ℝ) * h) c i = c i := by
        simpa using uniformizedAdjoint_zero P μ c i
      rw [h0]
      simpa using hw0 i
  | succ n ih =>
      rcases ih with ⟨η, hη_nn, hη_sum, hle⟩
      set err : Fin N → ℝ := fun i =>
        uniformizedAdjoint P μ h (w_hi n) i - truncPoissonAdjoint P (μ * h) K (w_hi n) i
      have herr_spec := uniformizedAdjoint_sub_trunc_nonneg_sum_le hP hrow hμ hh K (hw_nn n)
      have herr_nn : ∀ i, 0 ≤ err i := herr_spec.1
      have herr_sum : ∑ i : Fin N, err i ≤ (∑ i : Fin N, w_hi n i) * poissonTail K (μ * h) :=
        herr_spec.2
      set η' : Fin N → ℝ := fun i => err i + uniformizedAdjoint P μ h η i
      refine ⟨η', fun i => add_nonneg (herr_nn i) (uniformizedAdjoint_nonneg hP hμ hh hη_nn i), ?_, ?_⟩
      · calc
          ∑ i : Fin N, η' i
              = (∑ i : Fin N, err i) + ∑ i : Fin N, uniformizedAdjoint P μ h η i :=
                Finset.sum_add_distrib
          _ ≤ (∑ i : Fin N, w_hi n i) * poissonTail K (μ * h) + ∑ i : Fin N, η i :=
                add_le_add herr_sum (uniformizedAdjoint_sum_le hP hrow hμ hh hη_nn)
          _ ≤ r n + (∑ i : Fin N, w_hi n i) * poissonTail K (μ * h) := by linarith
          _ ≤ r (n + 1) := hstep_r n
      · intro i
        have ht : ((n + 1 : ℕ) : ℝ) * h = (n : ℝ) * h + h := by push_cast; ring
        rw [ht]
        have hdec := uniformizedAdjoint_step_upper_decomp hP hrow hμ
          (mul_nonneg (Nat.cast_nonneg n) hh) hh K hle i
        linarith [hstep_w n i]

/-- Multi-step downward directed-rounding induction: if `0 ≤ w_lo(n)` drops below each truncated
Poisson step, then `w_lo(n) ≤ w(n h)` entrywise everywhere. -/
theorem multistep_lower_enclosure {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ h : ℝ} (hμ : 0 ≤ μ) (hh : 0 ≤ h) (K : ℕ) {c : Fin N → ℝ}
    (w_lo : ℕ → Fin N → ℝ)
    (hw_nn : ∀ n i, 0 ≤ w_lo n i)
    (hw0 : ∀ i, w_lo 0 i ≤ c i)
    (hstep : ∀ n i, w_lo (n + 1) i ≤ truncPoissonAdjoint P (μ * h) K (w_lo n) i) :
    ∀ n i, w_lo n i ≤ uniformizedAdjoint P μ (n * h) c i := by
  intro n
  induction n with
  | zero =>
      intro i
      have h0 : uniformizedAdjoint P μ (((0 : ℕ) : ℝ) * h) c i = c i := by
        simpa using uniformizedAdjoint_zero P μ c i
      rw [h0]
      exact hw0 i
  | succ n ih =>
      intro i
      have hsemi : uniformizedAdjoint P μ ((n + 1 : ℕ) * h) c i =
          uniformizedAdjoint P μ h (uniformizedAdjoint P μ (n * h) c) i := by
        have ht : ((n + 1 : ℕ) : ℝ) * h = (n : ℝ) * h + h := by push_cast; ring
        rw [ht, uniformizedAdjoint_semigroup hP hrow hμ (mul_nonneg (Nat.cast_nonneg n) hh) hh c]
      rw [hsemi]
      have htrunc_le_exact : truncPoissonAdjoint P (μ * h) K (w_lo n) i ≤
          uniformizedAdjoint P μ h (w_lo n) i := by
        have hspec := uniformizedAdjoint_sub_trunc_nonneg_sum_le hP hrow hμ hh K (hw_nn n)
        linarith [hspec.1 i]
      have hexact_mono : uniformizedAdjoint P μ h (w_lo n) i ≤
          uniformizedAdjoint P μ h (uniformizedAdjoint P μ (n * h) c) i :=
        uniformizedAdjoint_mono hP hrow hμ hh ih i
      exact (hstep n i).trans (htrunc_le_exact.trans hexact_mono)

private lemma inner_le_const_mul_sum {N : ℕ} {v x : Fin N → ℝ} {M : ℝ}
    (hv : ∀ i, 0 ≤ v i) (hx : ∀ i, x i ≤ M) :
    (∑ i : Fin N, v i * x i) ≤ M * ∑ i : Fin N, v i := by
  calc
    ∑ i : Fin N, v i * x i
        ≤ ∑ i : Fin N, v i * M :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hx i) (hv i)
    _ = M * ∑ i : Fin N, v i := by rw [← Finset.sum_mul, mul_comm]

/-- Single subinterval continuous-time upper enclosure on `u = μ * τ ∈ [u_a, u_b]`. -/
theorem continuous_interval_upper_enclosure {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t_n τ : ℝ} (hμ : 0 ≤ μ) (htn : 0 ≤ t_n) (hτ : 0 ≤ τ)
    {K : ℕ} {u_a u_b : ℝ} (hua : 0 ≤ u_a) (h1 : u_a ≤ μ * τ) (h2 : μ * τ ≤ u_b)
    {c w_hat η x_hi : Fin N → ℝ} {r_n M₀ : ℝ}
    (hw_nn : ∀ i, 0 ≤ w_hat i)
    (hη_nn : ∀ i, 0 ≤ η i)
    (hη_sum : ∑ i : Fin N, η i ≤ r_n)
    (hbound_w : ∀ i, uniformizedAdjoint P μ t_n c i ≤ w_hat i + η i)
    (hx_nn : ∀ i, 0 ≤ x_hi i)
    (hx_le : ∀ i, x_hi i ≤ M₀)
    (hM₀ : 0 ≤ M₀)
    (s_hi : ℕ → ℝ)
    (hs_hi : ∀ k ≤ K, (∑ i : Fin N, adjMatPow P k w_hat i * x_hi i) ≤ s_hi k) :
    (∑ i : Fin N, uniformizedAdjoint P μ (t_n + τ) c i * x_hi i) ≤
      (∑ k ∈ Finset.range (K + 1), poissonWeightMax k u_a u_b * s_hi k) +
        M₀ * ((∑ i : Fin N, w_hat i) * poissonTail K u_b + r_n) := by
  set err : Fin N → ℝ := fun i =>
    uniformizedAdjoint P μ τ w_hat i - truncPoissonAdjoint P (μ * τ) K w_hat i
  have herr_spec := uniformizedAdjoint_sub_trunc_nonneg_sum_le hP hrow hμ hτ K hw_nn
  have herr_nn : ∀ i, 0 ≤ err i := herr_spec.1
  have herr_sum : ∑ i : Fin N, err i ≤ (∑ i : Fin N, w_hat i) * poissonTail K (μ * τ) :=
    herr_spec.2
  have hpointwise : ∀ i : Fin N,
      uniformizedAdjoint P μ (t_n + τ) c i ≤
        truncPoissonAdjoint P (μ * τ) K w_hat i + err i + uniformizedAdjoint P μ τ η i :=
    fun i => uniformizedAdjoint_step_upper_decomp hP hrow hμ htn hτ K hbound_w i
  have hsum_split :
      (∑ i : Fin N, uniformizedAdjoint P μ (t_n + τ) c i * x_hi i) ≤
        (∑ i : Fin N, truncPoissonAdjoint P (μ * τ) K w_hat i * x_hi i) +
          (∑ i : Fin N, err i * x_hi i) +
          (∑ i : Fin N, uniformizedAdjoint P μ τ η i * x_hi i) := by
    calc
      ∑ i : Fin N, uniformizedAdjoint P μ (t_n + τ) c i * x_hi i
          ≤ ∑ i : Fin N,
              (truncPoissonAdjoint P (μ * τ) K w_hat i + err i +
                uniformizedAdjoint P μ τ η i) * x_hi i :=
            Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hpointwise i) (hx_nn i)
      _ = ∑ i : Fin N,
            ((truncPoissonAdjoint P (μ * τ) K w_hat i * x_hi i + err i * x_hi i) +
              uniformizedAdjoint P μ τ η i * x_hi i) := by
            refine Finset.sum_congr rfl fun i _ => by ring
      _ = (∑ i : Fin N, truncPoissonAdjoint P (μ * τ) K w_hat i * x_hi i) +
            (∑ i : Fin N, err i * x_hi i) +
            (∑ i : Fin N, uniformizedAdjoint P μ τ η i * x_hi i) := by
            rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hterm1 :
      (∑ i : Fin N, truncPoissonAdjoint P (μ * τ) K w_hat i * x_hi i) ≤
        ∑ k ∈ Finset.range (K + 1), poissonWeightMax k u_a u_b * s_hi k := by
    calc
      ∑ i : Fin N, truncPoissonAdjoint P (μ * τ) K w_hat i * x_hi i
          = ∑ i : Fin N, ∑ k ∈ Finset.range (K + 1),
              poissonWeight k (μ * τ) * (adjMatPow P k w_hat i * x_hi i) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            unfold truncPoissonAdjoint
            rw [Finset.sum_mul]
            refine Finset.sum_congr rfl fun k _ => by ring
      _ = ∑ k ∈ Finset.range (K + 1),
            poissonWeight k (μ * τ) * (∑ i : Fin N, adjMatPow P k w_hat i * x_hi i) := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun k _ => by rw [Finset.mul_sum]
      _ ≤ ∑ k ∈ Finset.range (K + 1), poissonWeightMax k u_a u_b * s_hi k := by
            refine Finset.sum_le_sum fun k hk => ?_
            have hk_le : k ≤ K := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
            have hs_nn : 0 ≤ ∑ i : Fin N, adjMatPow P k w_hat i * x_hi i :=
              Finset.sum_nonneg fun i _ => mul_nonneg (adjMatPow_nonneg hP hw_nn k i) (hx_nn i)
            have hp_nn : 0 ≤ poissonWeight k (μ * τ) := poissonWeight_nonneg (mul_nonneg hμ hτ)
            have hp_le : poissonWeight k (μ * τ) ≤ poissonWeightMax k u_a u_b :=
              poissonWeight_le_unimodalMax hua h1 h2
            exact mul_le_mul hp_le (hs_hi k hk_le) hs_nn (hp_nn.trans hp_le)
  have hterm2 :
      (∑ i : Fin N, err i * x_hi i) ≤ M₀ * ((∑ i : Fin N, w_hat i) * poissonTail K u_b) := by
    have h1_le := inner_le_const_mul_sum herr_nn hx_le
    have htail_le : poissonTail K (μ * τ) ≤ poissonTail K u_b :=
      poissonTail_mono (mul_nonneg hμ hτ) h2
    have hw_sum_nn : 0 ≤ ∑ i : Fin N, w_hat i := Finset.sum_nonneg fun i _ => hw_nn i
    have herr_ub : (∑ i : Fin N, err i) ≤ (∑ i : Fin N, w_hat i) * poissonTail K u_b :=
      herr_sum.trans (mul_le_mul_of_nonneg_left htail_le hw_sum_nn)
    exact h1_le.trans (mul_le_mul_of_nonneg_left herr_ub hM₀)
  have hterm3 : (∑ i : Fin N, uniformizedAdjoint P μ τ η i * x_hi i) ≤ M₀ * r_n := by
    have hadj_nn : ∀ i, 0 ≤ uniformizedAdjoint P μ τ η i :=
      uniformizedAdjoint_nonneg hP hμ hτ hη_nn
    have h1_le := inner_le_const_mul_sum hadj_nn hx_le
    have hsum_η : (∑ i : Fin N, uniformizedAdjoint P μ τ η i) ≤ r_n :=
      (uniformizedAdjoint_sum_le hP hrow hμ hτ hη_nn).trans hη_sum
    exact h1_le.trans (mul_le_mul_of_nonneg_left hsum_η hM₀)
  linarith [hsum_split, hterm1, hterm2, hterm3]

/-- Continuous-time partition cover upper enclosure over `[t_n, t_n + h]`:
if `R + 1` sub-intervals `[u_a r, u_b r]` cover `[0, μ * h]` and `B` upper-bounds every
sub-interval leaf, then the exact observable `⟨w(t_n + τ), x_hi⟩` stays below `B` for ALL `τ ∈ [0, h]`. -/
theorem continuous_partition_upper_enclosure {N : ℕ} {P : Fin N → Fin N → ℝ}
    (hP : ∀ i j, 0 ≤ P i j) (hrow : ∀ j, ∑ i : Fin N, P j i ≤ 1)
    {μ t_n h : ℝ} (hμ : 0 ≤ μ) (htn : 0 ≤ t_n)
    (K : ℕ) (R : ℕ) (u_a u_b : Fin (R + 1) → ℝ)
    (hua_nn : ∀ r, 0 ≤ u_a r)
    (hcover : ∀ u, 0 ≤ u → u ≤ μ * h → ∃ r : Fin (R + 1), u_a r ≤ u ∧ u ≤ u_b r)
    {c w_hat η x_hi : Fin N → ℝ} {r_n M₀ B : ℝ}
    (hw_nn : ∀ i, 0 ≤ w_hat i)
    (hη_nn : ∀ i, 0 ≤ η i)
    (hη_sum : ∑ i : Fin N, η i ≤ r_n)
    (hbound_w : ∀ i, uniformizedAdjoint P μ t_n c i ≤ w_hat i + η i)
    (hx_nn : ∀ i, 0 ≤ x_hi i)
    (hx_le : ∀ i, x_hi i ≤ M₀)
    (hM₀ : 0 ≤ M₀)
    (s_hi : ℕ → ℝ)
    (hs_hi : ∀ k ≤ K, (∑ i : Fin N, adjMatPow P k w_hat i * x_hi i) ≤ s_hi k)
    (hB : ∀ r : Fin (R + 1),
      (∑ k ∈ Finset.range (K + 1), poissonWeightMax k (u_a r) (u_b r) * s_hi k) +
        M₀ * ((∑ i : Fin N, w_hat i) * poissonTail K (u_b r) + r_n) ≤ B) :
    ∀ τ : ℝ, 0 ≤ τ → τ ≤ h →
      (∑ i : Fin N, uniformizedAdjoint P μ (t_n + τ) c i * x_hi i) ≤ B := by
  intro τ hτ0 hτh
  rcases hcover (μ * τ) (mul_nonneg hμ hτ0) (mul_le_mul_of_nonneg_left hτh hμ) with ⟨r, hr1, hr2⟩
  exact (continuous_interval_upper_enclosure hP hrow hμ htn hτ0 (hua_nn r) hr1 hr2
    hw_nn hη_nn hη_sum hbound_w hx_nn hx_le hM₀ s_hi hs_hi).trans (hB r)

end EnclosureInduction

/-! ## Section 5: Graph Laplacian & Robin-boundary generator uniformization -/

section GraphLaplacian

/-- Generator `A` of a general diffusive / Metzler network with off-diagonal conductances
`g i j ≥ 0` (`g i i = 0`) and nonnegative boundary cooling rates `b i ≥ 0`. -/
def graphLaplacianGen {N : ℕ} (g : Fin N → Fin N → ℝ) (b : Fin N → ℝ) (i j : Fin N) : ℝ :=
  if i = j then -((∑ l : Fin N, g i l) + b i) else g i j

/-- Uniformized transition matrix `P = I + (1 / μ) A` for `graphLaplacianGen g b`. -/
def uniformizedMatrix {N : ℕ} (g : Fin N → Fin N → ℝ) (b : Fin N → ℝ) (μ : ℝ)
    (i j : Fin N) : ℝ :=
  (if i = j then (1 : ℝ) else 0) + graphLaplacianGen g b i j / μ

/-- Any graph Laplacian with nonnegative conductances `g i j ≥ 0`, `g i i = 0`, and nonnegative
boundary cooling `b i ≥ 0` uniformized at rate `μ > 0` dominating every row total rate
`∑ j, g i j + b i ≤ μ` yields an entrywise nonnegative, row-substochastic matrix `P = I + A / μ`. -/
theorem graphLaplacian_uniformized_substochastic {N : ℕ} (g : Fin N → Fin N → ℝ) (b : Fin N → ℝ)
    {μ : ℝ} (hμ : 0 < μ)
    (hg_diag : ∀ i, g i i = 0)
    (hg_nn : ∀ i j, 0 ≤ g i j)
    (hb_nn : ∀ i, 0 ≤ b i)
    (hdom : ∀ i, (∑ j : Fin N, g i j) + b i ≤ μ) :
    (∀ i j, 0 ≤ uniformizedMatrix g b μ i j) ∧
      (∀ i, (∑ j : Fin N, uniformizedMatrix g b μ i j) ≤ 1) := by
  refine ⟨?_, ?_⟩
  · intro i j
    unfold uniformizedMatrix graphLaplacianGen
    split_ifs with hij
    · rw [neg_div, ← sub_eq_add_neg, sub_nonneg]
      exact (div_le_one hμ).mpr (hdom i)
    · rw [zero_add]
      exact div_nonneg (hg_nn i j) hμ.le
  · intro i
    have hsplit : (∑ j : Fin N, uniformizedMatrix g b μ i j) =
        uniformizedMatrix g b μ i i + ∑ j ∈ Finset.univ.erase i, uniformizedMatrix g b μ i j :=
      (Finset.add_sum_erase Finset.univ (fun j => uniformizedMatrix g b μ i j) (Finset.mem_univ i)).symm
    have hdiag : uniformizedMatrix g b μ i i = 1 - ((∑ l : Fin N, g i l) + b i) / μ := by
      unfold uniformizedMatrix graphLaplacianGen
      simp only [↓reduceIte]
      ring
    have hoff : (∑ j ∈ Finset.univ.erase i, uniformizedMatrix g b μ i j) =
        (∑ j : Fin N, g i j) / μ := by
      have hcongr : (∑ j ∈ Finset.univ.erase i, uniformizedMatrix g b μ i j) =
          ∑ j ∈ Finset.univ.erase i, g i j / μ := by
        refine Finset.sum_congr rfl fun j hj => ?_
        have hne : i ≠ j := Ne.symm (Finset.ne_of_mem_erase hj)
        unfold uniformizedMatrix graphLaplacianGen
        simp [hne]
      rw [hcongr, ← Finset.sum_div]
      have hsum_g : (∑ j ∈ Finset.univ.erase i, g i j) = ∑ j : Fin N, g i j := by
        have := Finset.add_sum_erase Finset.univ (fun j => g i j) (Finset.mem_univ i)
        rw [hg_diag i, zero_add] at this
        exact this
      rw [hsum_g]
    rw [hsplit, hdiag, hoff]
    have hsimp : 1 - ((∑ l : Fin N, g i l) + b i) / μ + (∑ j : Fin N, g i j) / μ = 1 - b i / μ := by
      ring
    rw [hsimp, sub_le_self_iff]
    exact div_nonneg (hb_nn i) hμ.le

end GraphLaplacian

end
end PositiveAdjointODE
