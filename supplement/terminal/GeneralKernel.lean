import KernelCore
import PowerLawFilter

/-!
# Concrete filter instantiations and critical-line phase transitions

Re-exports all family-independent general-filter theory from `KernelCore`
(same `GeneralKernel` namespace and exact public signatures) and supplies three
concrete instantiations and sharp phase transitions:
- `powerLawFamily`: polynomial filters `(j + 1)^(-z)`
- `stretchedExpFamily` & `stretched_exp_separation`: `exp(-θ j^α)` separating
  autonomous `Ω((ln(1/δ))^(1/α))` from clocked `O(log log (1/δ))`
- `logPowerSub` & `logPowerSuper`: separating `R(p) ≍ (ln p)^(-γ) → 0`
  (`K_clk ≥ Ω((ln(1/δ))^γ)`) from `R(p) ≍ (ln p)^(+γ) → ∞` (`K_clk ≤ O(ln(1/δ))`).
-/

namespace GeneralKernel
noncomputable section
open Classical Real Filter Topology Set Checkpoint

/-! ## Part C: Instantiations and critical-line phase transitions -/

/-! ### 1. Power-law kernel family -/

def powerLawFamily {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) : KernelFamily a b :=
  PowerLaw.toKernelFamily ha hab

/-! ### 2. Stretched-exponential kernel family and exponential separation -/

private theorem stretchedExp_mvt_bounds {α θ : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1) (hθ : 0 < θ)
    {j : ℕ} (hj : 1 ≤ j) :
    θ * α * ((j : ℝ) + 1) ^ (α - 1) * Real.exp (-θ * ((j : ℝ) + 1) ^ α) ≤
      Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j : ℝ) + 1) ^ α) ∧
    Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j : ℝ) + 1) ^ α) ≤
      θ * α * (j : ℝ) ^ (α - 1) * Real.exp (-θ * (j : ℝ) ^ α) := by
  let f : ℝ → ℝ := fun t => Real.exp (-θ * t ^ α)
  let df : ℝ → ℝ := fun t => Real.exp (-θ * t ^ α) * (-θ * (α * t ^ (α - 1)))
  have hjpos : (0 : ℝ) < j := by exact_mod_cast hj
  have hderiv (t : ℝ) (ht : t ∈ Icc (j : ℝ) ((j : ℝ) + 1)) : HasDerivAt f (df t) t := by
    have ht0 : 0 < t := hjpos.trans_le ht.1
    exact ((Real.hasDerivAt_rpow_const (Or.inl ht0.ne')).const_mul (-θ)).exp
  have hcont : ContinuousOn f (Icc (j : ℝ) ((j : ℝ) + 1)) := fun t ht =>
    (hderiv t ht).continuousAt.continuousWithinAt
  obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope f df (show (j : ℝ) < (j : ℝ) + 1 by linarith) hcont
    (fun t ht => hderiv t ⟨ht.1.le, ht.2.le⟩)
  have hξpos : 0 < ξ := hjpos.trans hξ.1
  have hf_eq : f (j : ℝ) - f ((j : ℝ) + 1) = θ * α * ξ ^ (α - 1) * Real.exp (-θ * ξ ^ α) := by
    have hdiff1 : ((j : ℝ) + 1) - (j : ℝ) = 1 := by ring
    rw [hdiff1, div_one] at heq
    dsimp only [f, df] at heq ⊢
    linarith
  have hg_lo : θ * α * ((j : ℝ) + 1) ^ (α - 1) * Real.exp (-θ * ((j : ℝ) + 1) ^ α) ≤
      θ * α * ξ ^ (α - 1) * Real.exp (-θ * ξ ^ α) := by
    have hp1 : ((j : ℝ) + 1) ^ (α - 1) ≤ ξ ^ (α - 1) :=
      Real.rpow_le_rpow_of_nonpos hξpos hξ.2.le (by linarith)
    have hp2 : Real.exp (-θ * ((j : ℝ) + 1) ^ α) ≤ Real.exp (-θ * ξ ^ α) := by
      apply Real.exp_le_exp.mpr
      have hrp : ξ ^ α ≤ ((j : ℝ) + 1) ^ α := Real.rpow_le_rpow hξpos.le hξ.2.le hα0.le
      nlinarith
    have hmul := mul_le_mul hp1 hp2 (Real.exp_pos _).le (Real.rpow_pos_of_pos hξpos _).le
    rw [mul_assoc (θ * α), mul_assoc (θ * α)]
    exact mul_le_mul_of_nonneg_left hmul (by positivity)
  have hg_hi : θ * α * ξ ^ (α - 1) * Real.exp (-θ * ξ ^ α) ≤
      θ * α * (j : ℝ) ^ (α - 1) * Real.exp (-θ * (j : ℝ) ^ α) := by
    have hp1 : ξ ^ (α - 1) ≤ (j : ℝ) ^ (α - 1) :=
      Real.rpow_le_rpow_of_nonpos hjpos hξ.1.le (by linarith)
    have hp2 : Real.exp (-θ * ξ ^ α) ≤ Real.exp (-θ * (j : ℝ) ^ α) := by
      apply Real.exp_le_exp.mpr
      have hrp : (j : ℝ) ^ α ≤ ξ ^ α := Real.rpow_le_rpow hjpos.le hξ.1.le hα0.le
      nlinarith
    have hmul := mul_le_mul hp1 hp2 (Real.exp_pos _).le (Real.rpow_pos_of_pos hjpos _).le
    rw [mul_assoc (θ * α), mul_assoc (θ * α)]
    exact mul_le_mul_of_nonneg_left hmul (by positivity)
  have hdiff_eq : Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j : ℝ) + 1) ^ α) =
      f (j : ℝ) - f ((j : ℝ) + 1) := rfl
  rw [hdiff_eq]
  constructor <;> linarith

private theorem stretchedExp_gain {α θ₁ θ₂ : ℝ} (hα0 : 0 < α) (_hα1 : α ≤ 1)
    (hθ₁ : 1 ≤ θ₁) (hθ₁₂ : θ₁ ≤ θ₂) {j : ℕ} (hj : 1 ≤ j) :
    ((θ₁ / θ₂) * Real.exp (θ₂ - θ₁)) * (Real.exp (-θ₂ * (j : ℝ) ^ α) - Real.exp (-θ₂ * ((j : ℝ) + 1) ^ α)) ≤
      Real.exp (-θ₁ * (j : ℝ) ^ α) - Real.exp (-θ₁ * ((j : ℝ) + 1) ^ α) := by
  let κ := (θ₁ / θ₂) * Real.exp (θ₂ - θ₁)
  let h : ℝ → ℝ := fun t => Real.exp (-θ₁ * t ^ α) - κ * Real.exp (-θ₂ * t ^ α)
  let dh : ℝ → ℝ := fun t =>
    Real.exp (-θ₁ * t ^ α) * (-θ₁ * (α * t ^ (α - 1))) -
      κ * (Real.exp (-θ₂ * t ^ α) * (-θ₂ * (α * t ^ (α - 1))))
  have hjpos : (0 : ℝ) < j := by exact_mod_cast hj
  have hθ₁pos : 0 < θ₁ := by linarith
  have hθ₂pos : 0 < θ₂ := by linarith
  have hderiv (t : ℝ) (ht : t ∈ Icc (j : ℝ) ((j : ℝ) + 1)) : HasDerivAt h (dh t) t := by
    have ht0 : 0 < t := hjpos.trans_le ht.1
    exact ((Real.hasDerivAt_rpow_const (Or.inl ht0.ne')).const_mul (-θ₁)).exp.sub
      (((Real.hasDerivAt_rpow_const (Or.inl ht0.ne')).const_mul (-θ₂)).exp.const_mul κ)
  have hcont : ContinuousOn h (Icc (j : ℝ) ((j : ℝ) + 1)) := fun t ht =>
    (hderiv t ht).continuousAt.continuousWithinAt
  obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope h dh (show (j : ℝ) < (j : ℝ) + 1 by linarith) hcont
    (fun t ht => hderiv t ⟨ht.1.le, ht.2.le⟩)
  have hξ1 : 1 ≤ ξ := by
    have : (1 : ℝ) ≤ j := by exact_mod_cast hj
    linarith [hξ.1]
  have hξα : 1 ≤ ξ ^ α := Real.one_le_rpow hξ1 hα0.le
  have hexp_le : Real.exp (θ₂ - θ₁) ≤ Real.exp ((θ₂ - θ₁) * ξ ^ α) := by
    apply Real.exp_le_exp.mpr
    nlinarith [sub_nonneg.mpr hθ₁₂]
  have hsplit_exp : Real.exp (-θ₁ * ξ ^ α) = Real.exp ((θ₂ - θ₁) * ξ ^ α) * Real.exp (-θ₂ * ξ ^ α) := by
    rw [← Real.exp_add]; ring_nf
  have hκθ₂ : κ * θ₂ = θ₁ * Real.exp (θ₂ - θ₁) := by
    dsimp only [κ]; field_simp [hθ₂pos.ne']
  have hdh_nonpos : dh ξ ≤ 0 := by
    have hfac : dh ξ = α * ξ ^ (α - 1) * Real.exp (-θ₂ * ξ ^ α) *
        (κ * θ₂ - θ₁ * Real.exp ((θ₂ - θ₁) * ξ ^ α)) := by
      dsimp only [dh]
      rw [hsplit_exp]
      ring
    rw [hfac, hκθ₂]
    refine mul_nonpos_of_nonneg_of_nonpos (by positivity) ?_
    nlinarith [mul_le_mul_of_nonneg_left hexp_le hθ₁pos.le]
  have hdiff1 : ((j : ℝ) + 1) - (j : ℝ) = 1 := by ring
  rw [hdiff1, div_one] at heq
  dsimp only [h] at heq
  linarith

private theorem stretchedExp_gain_gt_one {θ₁ θ₂ : ℝ} (hθ₁ : 1 ≤ θ₁) (hθ₁₂ : θ₁ < θ₂) :
    1 < (θ₁ / θ₂) * Real.exp (θ₂ - θ₁) := by
  have hθ₁pos : 0 < θ₁ := by linarith
  have hθ₂pos : 0 < θ₂ := by linarith
  have hexp : (θ₂ - θ₁) + 1 < Real.exp (θ₂ - θ₁) := Real.add_one_lt_exp (sub_pos.mpr hθ₁₂).ne'
  have hmul : θ₂ < θ₁ * Real.exp (θ₂ - θ₁) := by
    nlinarith [mul_le_mul_of_nonneg_left (show (1 : ℝ) ≤ θ₁ from hθ₁) (sub_nonneg.mpr hθ₁₂.le)]
  rw [mul_comm (θ₁ / θ₂), ← mul_div_assoc, one_lt_div hθ₂pos]
  rwa [mul_comm]

private theorem stretchedExp_below_cross {α a b : ℝ} (hα0 : 0 < α) (_hab : a < b)
    (j : ℕ) (hj : j < 1) {θ : ℝ} (hθ : θ ∈ Icc a b) :
    Real.exp (-a * (j : ℝ) ^ α) - Real.exp (-a * ((j + 1 : ℕ) : ℝ) ^ α) ≤
      Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j + 1 : ℕ) : ℝ) ^ α) ∧
    Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j + 1 : ℕ) : ℝ) ^ α) ≤
      Real.exp (-b * (j : ℝ) ^ α) - Real.exp (-b * ((j + 1 : ℕ) : ℝ) ^ α) := by
  have hj0 : j = 0 := by omega
  subst hj0
  simp only [Nat.cast_zero, Real.zero_rpow hα0.ne', mul_zero, Real.exp_zero, zero_add,
    Nat.cast_one, Real.one_rpow, mul_one]
  have h1 := Real.exp_le_exp.mpr (by linarith [hθ.1] : -θ ≤ -a)
  have h2 := Real.exp_le_exp.mpr (by linarith [hθ.2] : -b ≤ -θ)
  exact ⟨by linarith, by linarith⟩

private theorem stretchedExp_above_cross {α a b : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ha : 1 ≤ a) (_hab : a < b) (j : ℕ) (hj : 1 ≤ j) {θ : ℝ} (hθ : θ ∈ Icc a b) :
    Real.exp (-b * (j : ℝ) ^ α) - Real.exp (-b * ((j + 1 : ℕ) : ℝ) ^ α) ≤
      Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j + 1 : ℕ) : ℝ) ^ α) ∧
    Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j + 1 : ℕ) : ℝ) ^ α) ≤
      Real.exp (-a * (j : ℝ) ^ α) - Real.exp (-a * ((j + 1 : ℕ) : ℝ) ^ α) := by
  have ha_gt1 : 1 ≤ θ := ha.trans hθ.1
  have hpush : ((j + 1 : ℕ) : ℝ) = (j : ℝ) + 1 := by push_cast; ring
  rw [hpush]
  constructor
  · rcases eq_or_lt_of_le hθ.2 with rfl | hlt
    · exact le_rfl
    · have hg := (stretchedExp_gain_gt_one ha_gt1 hlt).le
      have hpos : 0 ≤ Real.exp (-b * (j : ℝ) ^ α) - Real.exp (-b * ((j : ℝ) + 1) ^ α) := by
        have hb0 : 0 < b := by linarith
        exact (stretchedExp_mvt_bounds hα0 hα1 hb0 hj).1.trans' (by positivity)
      have hm := stretchedExp_gain hα0 hα1 ha_gt1 hθ.2 hj
      linarith [le_mul_of_one_le_left hpos hg]
  · rcases eq_or_lt_of_le hθ.1 with rfl | hlt
    · exact le_rfl
    · have hg := (stretchedExp_gain_gt_one ha hlt).le
      have hpos : 0 ≤ Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j : ℝ) + 1) ^ α) := by
        have hθ0 : 0 < θ := by linarith
        exact (stretchedExp_mvt_bounds hα0 hα1 hθ0 hj).1.trans' (by positivity)
      have hm := stretchedExp_gain hα0 hα1 ha hθ.1 hj
      linarith [le_mul_of_one_le_left hpos hg]

private theorem stretchedExp_weight_antitone {α θ : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1)
    (hθ0 : 0 < θ) {i j : ℕ} (hi : 1 ≤ i) (hij : i ≤ j) :
    Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j + 1 : ℕ) : ℝ) ^ α) ≤
      Real.exp (-θ * (i : ℝ) ^ α) - Real.exp (-θ * ((i + 1 : ℕ) : ℝ) ^ α) := by
  induction hij with
  | refl => exact le_rfl
  | @step m hm ih =>
    have hm1 : 1 ≤ m := hi.trans hm
    have h1 := (stretchedExp_mvt_bounds hα0 hα1 hθ0 hm1).1
    have h2 := (stretchedExp_mvt_bounds hα0 hα1 hθ0 (by omega : 1 ≤ m + 1)).2
    have h1' : θ * α * ((m : ℝ) + 1) ^ (α - 1) * Real.exp (-θ * ((m : ℝ) + 1) ^ α) ≤
        Real.exp (-θ * (m : ℝ) ^ α) - Real.exp (-θ * ((m + 1 : ℕ) : ℝ) ^ α) := by
      push_cast; exact h1
    have h2' : Real.exp (-θ * ((m + 1 : ℕ) : ℝ) ^ α) - Real.exp (-θ * ((m + 2 : ℕ) : ℝ) ^ α) ≤
        θ * α * ((m : ℝ) + 1) ^ (α - 1) * Real.exp (-θ * ((m : ℝ) + 1) ^ α) := by
      rw [show ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 by push_cast; ring,
        show ((m + 2 : ℕ) : ℝ) = ((m : ℝ) + 1) + 1 by push_cast; ring]
      push_cast at h2; exact h2
    change Real.exp (-θ * ((m + 1 : ℕ) : ℝ) ^ α) - Real.exp (-θ * ((m + 2 : ℕ) : ℝ) ^ α) ≤
      Real.exp (-θ * (i : ℝ) ^ α) - Real.exp (-θ * ((i + 1 : ℕ) : ℝ) ^ α)
    linarith

def stretchedExpFamily {α a b : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1) (ha : 1 ≤ a) (hab : a < b) :
    KernelFamily a b where
  k := 1
  hk := le_rfl
  hab := hab
  S θ j := Real.exp (-θ * (j : ℝ) ^ α)
  S_zero θ _ := by simp [Real.zero_rpow hα0.ne']
  S_antitone_age θ hθ i j hij := by
    apply Real.exp_le_exp.mpr
    have hpow : (i : ℝ) ^ α ≤ (j : ℝ) ^ α := Real.rpow_le_rpow (Nat.cast_nonneg _)
      (Nat.cast_le.mpr hij) hα0.le
    nlinarith [show 0 ≤ θ by linarith [hθ.1]]
  S_nonneg θ _ j := (Real.exp_pos _).le
  S_tendsto θ hθ := by
    have hθ0 : 0 < θ := by linarith [hθ.1]
    have hpow : Tendsto (fun j : ℕ => (j : ℝ) ^ α) atTop atTop :=
      (tendsto_rpow_atTop hα0).comp tendsto_natCast_atTop_atTop
    have hbot : Tendsto (fun j : ℕ => -θ * (j : ℝ) ^ α) atTop atBot :=
      Tendsto.const_mul_atTop_of_neg (by linarith) hpow
    exact Real.tendsto_exp_atBot.comp hbot
  below_cross j hj θ hθ := stretchedExp_below_cross hα0 hab j hj hθ
  above_cross j hj θ hθ := stretchedExp_above_cross hα0 hα1 ha hab j hj hθ
  weight_antitone_a _ _ hi hij := stretchedExp_weight_antitone hα0 hα1 (by linarith) hi hij
  weight_antitone_b _ _ hi hij := stretchedExp_weight_antitone hα0 hα1 (by linarith) hi hij

private lemma stretchedExp_tail_dom {cExp : ℝ} (hcExp : 0 < cExp) {α : ℝ} (_hα0 : 0 < α)
    (m : ℕ) (hmα : 2 ≤ (m : ℝ) * α) (p : ℕ) :
    Real.exp (-cExp * ((p : ℝ) + 1) ^ α) ≤
      ((m : ℝ) / cExp) ^ m * ((p : ℝ) + 1) ^ (-2 : ℝ) := by
  have hm_pos : 0 < m := by
    by_contra hm0
    have h0 : m = 0 := by omega
    subst h0
    simp at hmα
    linarith
  let x := ((p : ℝ) + 1) ^ α
  have hx_pos : 0 < x := Real.rpow_pos_of_pos (by positivity) _
  have hy0 : 0 ≤ cExp * x / m := by positivity
  have hstep : cExp * x / m ≤ Real.exp (cExp * x / m) := by
    linarith [Real.add_one_le_exp (cExp * x / m)]
  have hpow : (cExp * x / m) ^ m ≤ Real.exp (cExp * x) := by
    have hm1 := pow_le_pow_left₀ hy0 hstep m
    rwa [← Real.exp_natCast_mul, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr hm_pos.ne')] at hm1
  have hpow_inv : Real.exp (-cExp * x) ≤ ((m : ℝ) / cExp) ^ m * x ^ (-(m : ℝ)) := by
    have hdiv : Real.exp (-cExp * x) = 1 / Real.exp (cExp * x) := by
      rw [show (-cExp * x) = -(cExp * x) by ring, Real.exp_neg, one_div]
    rw [hdiv]
    have hc_pos : 0 < (cExp * x / m) ^ m := pow_pos (by positivity) _
    refine (one_div_le_one_div_of_le hc_pos hpow).trans_eq ?_
    rw [div_pow, div_pow, mul_pow, Real.rpow_neg hx_pos.le, Real.rpow_natCast]
    field_simp [hcExp.ne', hx_pos.ne']
  have hx_ge1 : 1 ≤ (p : ℝ) + 1 := by linarith
  have hx_m : ((p : ℝ) + 1) ^ (2 : ℝ) ≤ x ^ (m : ℝ) := by
    dsimp only [x]
    rw [← Real.rpow_mul (by positivity)]
    exact Real.rpow_le_rpow_of_exponent_le hx_ge1 (mul_comm (m : ℝ) α ▸ hmα)
  have hxm_inv : x ^ (-(m : ℝ)) ≤ ((p : ℝ) + 1) ^ (-2 : ℝ) := by
    rw [Real.rpow_neg hx_pos.le, Real.rpow_neg (by positivity)]
    exact inv_anti₀ (by positivity) hx_m
  exact hpow_inv.trans (mul_le_mul_of_nonneg_left hxm_inv (by positivity))

private lemma stretchedExp_hpay {α a b r₁ r₂ : ℝ} (hα0 : 0 < α) (_hα1 : α ≤ 1)
    (ha0 : 0 < a) (hr₁₂ : r₁ < r₂) (hr₁_nn : 0 ≤ r₁) (hcExp : 0 < b - a * r₂ ^ α) :
    ∃ J₀ : ℕ, ∀ p : ℕ, J₀ ≤ p →
      Real.exp (-b * ((p : ℝ) + 1) ^ α) ≤
        a * α * ((⌊r₁ * ((p : ℝ) + 1)⌋₊ : ℝ) + 2) ^ (α - 1) *
          Real.exp (-a * ((⌊r₁ * ((p : ℝ) + 1)⌋₊ : ℝ) + 2) ^ α) := by
  let cExp := b - a * r₂ ^ α
  let m : ℕ := Nat.ceil (2 / α) + 1
  have hmα : 2 ≤ (m : ℝ) * α :=
    (div_le_iff₀ hα0).mp ((Nat.le_ceil (2 / α)).trans (by exact_mod_cast Nat.le_succ _))
  have hr₂_pos : 0 < r₂ := hr₁_nn.trans_lt hr₁₂
  let Kcoeff : ℝ := (r₂ ^ (1 - α) * ((m : ℝ) / cExp) ^ m) / (a * α)
  refine ⟨max (Nat.ceil (2 / (r₂ - r₁))) (Nat.ceil (max 1 Kcoeff)) + 1, fun p hp => ?_⟩
  let d := ⌊r₁ * ((p : ℝ) + 1)⌋₊
  have hp_gap : 2 / (r₂ - r₁) ≤ (p : ℝ) + 1 := by
    have hp_ceil : (Nat.ceil (2 / (r₂ - r₁)) : ℝ) ≤ p :=
      by exact_mod_cast (le_trans (le_max_left _ _) (Nat.le_trans (Nat.le_succ _) hp))
    exact (Nat.le_ceil _).trans (hp_ceil.trans (by linarith))
  have hd2 : (d : ℝ) + 2 ≤ r₂ * ((p : ℝ) + 1) := by
    have hfl : (d : ℝ) ≤ r₁ * ((p : ℝ) + 1) := Nat.floor_le (by positivity)
    have hmul : 2 ≤ (r₂ - r₁) * ((p : ℝ) + 1) :=
      mul_comm _ (r₂ - r₁) ▸ (div_le_iff₀ (sub_pos.mpr hr₁₂)).mp hp_gap
    linarith
  have h1 : (r₂ * ((p : ℝ) + 1)) ^ (α - 1) ≤ ((d : ℝ) + 2) ^ (α - 1) :=
    Real.rpow_le_rpow_of_nonpos (by positivity) hd2 (by linarith)
  have h2 : Real.exp (-a * (r₂ * ((p : ℝ) + 1)) ^ α) ≤ Real.exp (-a * ((d : ℝ) + 2) ^ α) := by
    apply Real.exp_le_exp.mpr
    have hrp := Real.rpow_le_rpow (by positivity) hd2 hα0.le
    nlinarith
  have hlow_w : a * α * (r₂ * ((p : ℝ) + 1)) ^ (α - 1) * Real.exp (-a * (r₂ * ((p : ℝ) + 1)) ^ α) ≤
      a * α * ((d : ℝ) + 2) ^ (α - 1) * Real.exp (-a * ((d : ℝ) + 2) ^ α) := by
    have hm := mul_le_mul h1 h2 (Real.exp_pos _).le (by positivity)
    have hm2 := mul_le_mul_of_nonneg_left hm (by positivity : 0 ≤ a * α)
    nlinarith
  have hK_le : Kcoeff ≤ (p : ℝ) + 1 := by
    have hc : (Nat.ceil (max 1 Kcoeff) : ℝ) ≤ p :=
      by exact_mod_cast (le_trans (le_max_right _ _) (Nat.le_trans (Nat.le_succ _) hp))
    exact (le_max_right 1 Kcoeff).trans ((Nat.le_ceil _).trans (hc.trans (by linarith)))
  have hexp_t := stretchedExp_tail_dom hcExp hα0 m hmα p
  have hp1_pos : (0 : ℝ) < (p : ℝ) + 1 := by positivity
  have hp1_ge1 : (1 : ℝ) ≤ (p : ℝ) + 1 := by linarith
  have hpow_neg : ((p : ℝ) + 1) ^ (-2 : ℝ) ≤ ((p : ℝ) + 1) ^ (-1 : ℝ) * ((p : ℝ) + 1) ^ (α - 1) := by
    rw [← Real.rpow_add hp1_pos]
    exact Real.rpow_le_rpow_of_exponent_le hp1_ge1 (by linarith)
  have hr₂_id : ((p : ℝ) + 1) ^ (α - 1) = r₂ ^ (1 - α) * (r₂ * ((p : ℝ) + 1)) ^ (α - 1) := by
    rw [Real.mul_rpow hr₂_pos.le hp1_pos.le, ← mul_assoc, ← Real.rpow_add hr₂_pos]
    simp
  have hcoeff_bd : ((m : ℝ) / cExp) ^ m * r₂ ^ (1 - α) * ((p : ℝ) + 1) ^ (-1 : ℝ) ≤ a * α := by
    rw [Real.rpow_neg hp1_pos.le, Real.rpow_one, mul_inv_le_iff₀ hp1_pos]
    have hmul := (div_le_iff₀ (by positivity : 0 < a * α)).mp hK_le
    nlinarith
  have hexp_bd : Real.exp (-cExp * ((p : ℝ) + 1) ^ α) ≤
      a * α * (r₂ * ((p : ℝ) + 1)) ^ (α - 1) := by
    have hstep1 : ((m : ℝ) / cExp) ^ m * ((p : ℝ) + 1) ^ (-2 : ℝ) ≤
        (((m : ℝ) / cExp) ^ m * r₂ ^ (1 - α) * ((p : ℝ) + 1) ^ (-1 : ℝ)) *
          (r₂ * ((p : ℝ) + 1)) ^ (α - 1) := by
      have hm := mul_le_mul_of_nonneg_left hpow_neg (by positivity : 0 ≤ ((m : ℝ) / cExp) ^ m)
      rw [hr₂_id] at hm
      exact hm.trans_eq (by ring)
    have hstep2 := mul_le_mul_of_nonneg_right hcoeff_bd (by positivity : 0 ≤ (r₂ * ((p : ℝ) + 1)) ^ (α - 1))
    exact hexp_t.trans (hstep1.trans hstep2)
  have hsplit : (-b * ((p : ℝ) + 1) ^ α) =
      (-cExp * ((p : ℝ) + 1) ^ α) + (-a * (r₂ * ((p : ℝ) + 1)) ^ α) := by
    rw [Real.mul_rpow hr₂_pos.le hp1_pos.le]
    dsimp only [cExp]
    ring
  rw [hsplit, Real.exp_add]
  exact (mul_le_mul_of_nonneg_right hexp_bd (Real.exp_pos _).le).trans hlow_w

private lemma stretched_exp_aut_lower {α a b : ℝ} (hα0 : 0 < α) (hb0 : 0 < b)
    (K : KernelFamily a b) (hk : K.k = 1)
    (hSb : ∀ m : ℕ, K.S b m = Real.exp (-b * (m : ℝ) ^ α))
    {δ : ℝ} (hδpos : 0 < δ) (hneg_log : Real.log 2 ≤ (-Real.log δ) / 2)
    {K_st : ℕ} (A : Autonomous (Fin K_st) Bool ℝ)
    (safe : ∀ w, K.Accurate δ w (output A (fun _ => ()) w)) :
    ((1 / (2 * b)) ^ (1 / α) / 2) * (-Real.log δ) ^ (1 / α) ≤ (K_st : ℝ) := by
  have hKpos : 0 < K_st := Nat.zero_lt_of_lt A.start.isLt
  have hK1 : (1 : ℝ) ≤ K_st := by exact_mod_cast hKpos
  have hlow := K.autonomous_pumping_lower A safe
  rw [hk, hSb] at hlow
  have hlog := Real.log_le_log (Real.exp_pos _) hlow
  rw [Real.log_exp, Real.log_mul (by norm_num) hδpos.ne'] at hlog
  have hsub : (1 / 2 : ℝ) * (-Real.log δ) ≤ -(Real.log 2 + Real.log δ) := by linarith
  have hpow_le : (1 / (2 * b)) * (-Real.log δ) ≤ (1 + (K_st : ℝ)) ^ α := by
    have hcast : ((1 + K_st : ℕ) : ℝ) = 1 + (K_st : ℝ) := by push_cast; ring
    rw [hcast] at hlog
    have hb_le : -(Real.log 2 + Real.log δ) ≤ b * (1 + (K_st : ℝ)) ^ α := by linarith
    have hd := div_le_div_of_nonneg_right (hsub.trans hb_le) hb0.le
    rw [mul_div_cancel_left₀ _ hb0.ne'] at hd
    linarith [hd, show 1 / (2 * b) * (-Real.log δ) = (1 / 2 * (-Real.log δ)) / b by ring]
  have hnn : 0 ≤ -Real.log δ := by linarith [Real.log_pos (by norm_num : (1 : ℝ) < 2)]
  have hrpow := Real.rpow_le_rpow (by positivity)
    hpow_le (by positivity : 0 ≤ 1 / α)
  rw [← Real.rpow_mul (by positivity), mul_one_div_cancel hα0.ne', Real.rpow_one,
    Real.mul_rpow (by positivity) (by linarith [Real.log_pos (by norm_num : (1 : ℝ) < 2)] : 0 ≤ -Real.log δ)] at hrpow
  have h2K : 1 + (K_st : ℝ) ≤ 2 * (K_st : ℝ) := by linarith
  linarith [hrpow.trans h2K]

private lemma stretched_exp_clk_upper {α a b C : ℝ} (hα0 : 0 < α) (hb1 : 1 ≤ b)
    (hC_pos : 0 < C) (K : KernelFamily a b)
    (hSb : ∀ m : ℕ, K.S b m = Real.exp (-b * (m : ℝ) ^ α))
    (hsup : ∀ (H : ℕ) (δ : ℝ), K.S b H ≤ δ →
      ∃ (K_st : ℕ) (A : Clocked (Fin K_st) Bool ℝ),
        (K_st : ℝ) ≤ C * (Real.log (H + 1 : ℝ) + 1) ∧
        ∀ w, K.Accurate δ w (output A id w))
    {δ : ℝ} (hδpos : 0 < δ) (hneg_log_ge4 : 4 ≤ -Real.log δ) :
    ∃ (K_st : ℕ) (A : Clocked (Fin K_st) Bool ℝ),
      (K_st : ℝ) ≤ C * (Real.log 3 + 1 + 1 / α) * (Real.log (-Real.log δ) + 1) ∧
      ∀ w, K.Accurate δ w (output A id w) := by
  have hb0 : 0 < b := by linarith
  let H := Nat.ceil ((-Real.log δ / b) ^ (1 / α))
  have hHb : K.S b H ≤ δ := by
    rw [hSb]
    have hH_ge : (-Real.log δ / b) ^ (1 / α) ≤ (H : ℝ) := Nat.le_ceil _
    have hrp := Real.rpow_le_rpow (by positivity) hH_ge hα0.le
    rw [← Real.rpow_mul (by positivity), one_div_mul_cancel hα0.ne', Real.rpow_one] at hrp
    have hmul := (div_le_iff₀ hb0).mp hrp
    have hexp : Real.exp (-b * (H : ℝ) ^ α) ≤ Real.exp (Real.log δ) :=
      Real.exp_le_exp.mpr (by linarith)
    rwa [Real.exp_log hδpos] at hexp
  obtain ⟨K_st, A, hKbud, hAsafe⟩ := hsup H δ hHb
  refine ⟨K_st, A, ?_, hAsafe⟩
  have hH_lt : (H : ℝ) < (-Real.log δ / b) ^ (1 / α) + 1 :=
    Nat.ceil_lt_add_one (by positivity)
  have hdiv_le : -Real.log δ / b ≤ -Real.log δ := div_le_self (by linarith) hb1
  have hpow_le : (-Real.log δ / b) ^ (1 / α) ≤ (-Real.log δ) ^ (1 / α) :=
    Real.rpow_le_rpow (by positivity) hdiv_le (by positivity)
  have hpow_ge1 : 1 ≤ (-Real.log δ) ^ (1 / α) :=
    Real.one_le_rpow (by linarith) (by positivity)
  have hH1 : (H : ℝ) + 1 ≤ 3 * (-Real.log δ) ^ (1 / α) := by linarith
  have hlogH : Real.log ((H : ℝ) + 1) ≤ Real.log 3 + (1 / α) * Real.log (-Real.log δ) := by
    have h1 := Real.log_le_log (by positivity) hH1
    rw [Real.log_mul (by norm_num) (by positivity), Real.log_rpow (by linarith)] at h1
    exact h1
  have hlog2_ge0 : 0 ≤ Real.log (-Real.log δ) := Real.log_nonneg (by linarith)
  have hlog3_nn : 0 ≤ Real.log 3 := Real.log_nonneg (by norm_num)
  have hbound : Real.log ((H : ℝ) + 1) + 1 ≤
      (Real.log 3 + 1 + 1 / α) * (Real.log (-Real.log δ) + 1) := by
    have h1 : 0 ≤ (Real.log 3 + 1) * Real.log (-Real.log δ) := mul_nonneg (by linarith) hlog2_ge0
    have h2 : 0 ≤ 1 / α := by positivity
    have hexp : (Real.log 3 + 1 + 1 / α) * (Real.log (-Real.log δ) + 1) =
        (Real.log 3 + 1) * Real.log (-Real.log δ) + Real.log 3 + 1 +
          (1 / α) * Real.log (-Real.log δ) + 1 / α := by ring
    linarith [hlogH, h1, h2, hexp]
  have hKbud' : (K_st : ℝ) ≤ C * ((Real.log 3 + 1 + 1 / α) * (Real.log (-Real.log δ) + 1)) :=
    hKbud.trans (mul_le_mul_of_nonneg_left (by simpa using hbound) hC_pos.le)
  linarith

private lemma stretchedExpFamily_k {α a b : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ha : 1 ≤ a) (hab : a < b) :
    (stretchedExpFamily hα0 hα1 ha hab).k = 1 := rfl

private lemma stretchedExpFamily_S {α a b : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ha : 1 ≤ a) (hab : a < b) (θ : ℝ) (m : ℕ) :
    (stretchedExpFamily hα0 hα1 ha hab).S θ m = Real.exp (-θ * (m : ℝ) ^ α) := rfl

private lemma stretchedExp_supercritical_upper {α a b : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ha : 1 ≤ a) (hab : a < b) (K : KernelFamily a b) (hk : K.k = 1)
    (hS : ∀ θ (m : ℕ), K.S θ m = Real.exp (-θ * (m : ℝ) ^ α)) :
    ∃ C : ℝ, 0 < C ∧ ∀ (H : ℕ) (δ : ℝ), K.S b H ≤ δ →
      ∃ (K_st : ℕ) (A : Clocked (Fin K_st) Bool ℝ),
        (K_st : ℝ) ≤ C * (Real.log (H + 1 : ℝ) + 1) ∧ ∀ w, K.Accurate δ w (output A id w) := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  let κ := (a / b) * Real.exp (b - a)
  have hκ : 1 < κ := stretchedExp_gain_gt_one ha hab
  have hW_eq (θ : ℝ) (j : ℕ) : K.weight θ j =
      Real.exp (-θ * (j : ℝ) ^ α) - Real.exp (-θ * ((j : ℝ) + 1) ^ α) := by
    rw [KernelFamily.weight, hS, hS]
    push_cast; rfl
  have hgain (j : ℕ) (hj : 1 ≤ j) : κ * K.weight b j ≤ K.weight a j := by
    rw [hW_eq b j, hW_eq a j]
    dsimp only [κ]
    exact stretchedExp_gain hα0 hα1 ha hab.le hj
  have hWbpos (j : ℕ) (hj : 1 ≤ j) : 0 < K.weight b j := by
    rw [hW_eq b j]
    have h1 := (stretchedExp_mvt_bounds hα0 hα1 b0 hj).1
    exact (by positivity : 0 < b * α * ((j : ℝ) + 1) ^ (α - 1) *
      Real.exp (-b * ((j : ℝ) + 1) ^ α)).trans_le h1
  let ratio : ℝ := (b / a) ^ (1 / α)
  have hratio_gt1 : 1 < ratio := Real.one_lt_rpow ((one_lt_div a0).mpr hab) (by positivity)
  let r₁ : ℝ := 1 + (ratio - 1) / 3
  let r₂ : ℝ := 1 + 2 * (ratio - 1) / 3
  have hr₁1 : 1 < r₁ := by dsimp [r₁]; linarith
  have hr₁₂ : r₁ < r₂ := by dsimp [r₁, r₂]; linarith
  have hr₂_lt : r₂ < ratio := by dsimp [r₂]; linarith
  have hr₂_pos : 0 < r₂ := by linarith
  have hpow_r₂ : r₂ ^ α < ratio ^ α := Real.rpow_lt_rpow hr₂_pos.le hr₂_lt hα0
  have hratio_pow : ratio ^ α = b / a := by
    dsimp [ratio]
    rw [← Real.rpow_mul ((div_pos b0 a0).le), one_div_mul_cancel hα0.ne', Real.rpow_one]
  have har₂_lt : a * r₂ ^ α < b := by
    rw [hratio_pow] at hpow_r₂
    exact (lt_div_iff₀' a0).mp hpow_r₂
  obtain ⟨J₀, hJ₀⟩ := stretchedExp_hpay hα0 hα1 a0 hr₁₂ (by linarith) (sub_pos.mpr har₂_lt)
  have hpay (p : ℕ) (hp : J₀ ≤ p) :
      K.S b (p + 1) ≤ K.weight a (1 + ⌊r₁ * ((p : ℝ) + 1)⌋₊) := by
    have hp' := hJ₀ p hp
    have hcast : ((p : ℝ) + 1) = ((p + 1 : ℕ) : ℝ) := by push_cast; ring
    have hmvt := (stretchedExp_mvt_bounds hα0 hα1 a0 (by omega : 1 ≤ 1 + ⌊r₁ * ((p : ℝ) + 1)⌋₊)).1
    have hcast1 : ((1 + ⌊r₁ * ((p : ℝ) + 1)⌋₊ : ℕ) : ℝ) = (⌊r₁ * ((p : ℝ) + 1)⌋₊ : ℝ) + 1 := by
      push_cast; ring
    have hcast2 : (⌊r₁ * ((p : ℝ) + 1)⌋₊ : ℝ) + 1 + 1 = (⌊r₁ * ((p : ℝ) + 1)⌋₊ : ℝ) + 2 := by ring
    rw [hcast1, hcast2] at hmvt
    rw [hS, hW_eq, hcast1, hcast2, ← hcast]
    exact hp'.trans hmvt
  exact K.supercritical_geometric_upper hk hκ hgain hWbpos hr₁1 J₀ hpay

/-- Exponential separation for stretched-exponential kernels `exp(-θ j^α)` (`0 < α ≤ 1`,
`1 ≤ a < b`): autonomous predictors require `Ω((ln(1/δ))^(1/α))` states, whereas clocked
predictors require only `O(log log (1/δ))` states. -/
theorem stretched_exp_separation {α a b : ℝ} (hα0 : 0 < α) (hα1 : α ≤ 1)
    (ha : 1 ≤ a) (hab : a < b) :
    let K := stretchedExpFamily hα0 hα1 ha hab
    ∃ (cAut CClk δ₀ : ℝ), 0 < cAut ∧ 0 < CClk ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀,
        (∀ {K_st : ℕ} (A : Autonomous (Fin K_st) Bool ℝ),
          (∀ w, K.Accurate δ w (output A (fun _ => ()) w)) →
            cAut * (-Real.log δ) ^ (1 / α) ≤ (K_st : ℝ)) ∧
        (∃ (K_st : ℕ) (A : Clocked (Fin K_st) Bool ℝ),
          (K_st : ℝ) ≤ CClk * (Real.log (-Real.log δ) + 1) ∧
          ∀ w, K.Accurate δ w (output A id w)) := by
  intro K
  have b0 : 0 < b := by linarith
  have hb1 : 1 ≤ b := ha.trans hab.le
  obtain ⟨C, hC_pos, hsup⟩ := stretchedExp_supercritical_upper hα0 hα1 ha hab K
    (stretchedExpFamily_k hα0 hα1 ha hab) (fun θ m => stretchedExpFamily_S hα0 hα1 ha hab θ m)
  refine ⟨(1 / (2 * b)) ^ (1 / α) / 2, C * (Real.log 3 + 1 + 1 / α), Real.exp (-(4 * b)) / 2,
    by positivity, by positivity, by positivity, fun δ hδ => ?_⟩
  have hδpos : 0 < δ := hδ.1
  have h2δ_lt : 2 * δ < Real.exp (-(4 * b)) := by linarith [hδ.2]
  have hlog2_lt : Real.log 2 < 1 := by
    have h2 : (2 : ℝ) < Real.exp 1 := by linarith [Real.add_one_lt_exp (one_ne_zero : (1 : ℝ) ≠ 0)]
    linarith [Real.log_lt_log (by norm_num) h2, Real.log_exp 1]
  have hlogδ_lt : Real.log δ < -(4 * b) := by
    have h1 : Real.log (2 * δ) < Real.log (Real.exp (-(4 * b))) := Real.log_lt_log (by positivity) h2δ_lt
    rw [Real.log_mul (by norm_num) hδpos.ne', Real.log_exp] at h1
    linarith [Real.log_pos (by norm_num : (1 : ℝ) < 2)]
  have hneg_log_ge4 : 4 ≤ -Real.log δ := by linarith
  have hneg_log_half : Real.log 2 ≤ (-Real.log δ) / 2 := by linarith
  exact ⟨fun A safe => stretched_exp_aut_lower hα0 b0 K
      (stretchedExpFamily_k hα0 hα1 ha hab) (stretchedExpFamily_S hα0 hα1 ha hab b)
      hδpos hneg_log_half A safe,
    stretched_exp_clk_upper hα0 hb1 hC_pos K (stretchedExpFamily_S hα0 hα1 ha hab b)
      hsup hδpos hneg_log_ge4⟩

/-! ### 3. Critical-line log-power kernels and phase transitions at `b = a + 1` -/

section CriticalLine

/-- Shared `KernelFamily` constructor for tail profiles `S θ j = (g j) ^ (-θ)` where
`g 0 = 1`, `dg_log = (log ∘ g)' > 0` is antitone on `[0, ∞)`, `g → +∞`, and `exp 1 ≤ g 1 ^ a`. -/
private lemma rpowKernel_strictMono (g dg_log : ℝ → ℝ)
    (hg_pos : ∀ t ≥ 0, 0 < g t) (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (hdg_pos : ∀ t ≥ 0, 0 < dg_log t) {t₁ t₂ : ℝ} (ht₁ : 0 ≤ t₁) (hlt : t₁ < t₂) :
    g t₁ < g t₂ := by
  have hder : ∀ t ∈ Icc t₁ t₂, HasDerivAt g (g t * dg_log t) t :=
    fun t ht => hg_deriv t (ht₁.trans ht.1)
  obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope g (fun t => g t * dg_log t) hlt
    (fun t ht => (hder t ht).continuousAt.continuousWithinAt)
    (fun t ht => hder t ⟨ht.1.le, ht.2.le⟩)
  have hpos : 0 < g ξ * dg_log ξ :=
    mul_pos (hg_pos ξ (ht₁.trans hξ.1.le)) (hdg_pos ξ (ht₁.trans hξ.1.le))
  have hd : 0 < (g t₂ - g t₁) / (t₂ - t₁) := heq.symm ▸ hpos
  have hm := (div_pos_iff_of_pos_right (sub_pos.mpr hlt)).mp hd
  linarith

private lemma rpowKernel_mono (g dg_log : ℝ → ℝ)
    (hg_pos : ∀ t ≥ 0, 0 < g t) (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (hdg_pos : ∀ t ≥ 0, 0 < dg_log t) {t₁ t₂ : ℝ} (ht₁ : 0 ≤ t₁) (hle : t₁ ≤ t₂) :
    g t₁ ≤ g t₂ := by
  rcases eq_or_lt_of_le hle with rfl | hlt
  · exact le_rfl
  · exact (rpowKernel_strictMono g dg_log hg_pos hg_deriv hdg_pos ht₁ hlt).le

private lemma rpowKernel_g1_ge_one {a : ℝ} (ha0 : 0 < a) (g : ℝ → ℝ)
    (hg1_pos : 0 < g 1) (hg_exp : Real.exp 1 ≤ g 1 ^ a) : 1 ≤ g 1 := by
  by_contra hlt
  have h1 : g 1 < 1 := not_le.mp hlt
  have hp : g 1 ^ a ≤ 1 := Real.rpow_le_one hg1_pos.le h1.le ha0.le
  linarith [Real.add_one_lt_exp (one_ne_zero : (1 : ℝ) ≠ 0)]

private lemma rpowKernel_above_cross {a b : ℝ} (ha0 : 0 < a) (g dg_log : ℝ → ℝ)
    (hg_pos : ∀ t ≥ 0, 0 < g t) (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (hdg_pos : ∀ t ≥ 0, 0 < dg_log t) (hg_exp : Real.exp 1 ≤ g 1 ^ a)
    (j : ℕ) (hj : 1 ≤ j) {θ : ℝ} (hθ : θ ∈ Icc a b) :
    g (j : ℝ) ^ (-b) - g ((j + 1 : ℕ) : ℝ) ^ (-b) ≤
      g (j : ℝ) ^ (-θ) - g ((j + 1 : ℕ) : ℝ) ^ (-θ) ∧
    g (j : ℝ) ^ (-θ) - g ((j + 1 : ℕ) : ℝ) ^ (-θ) ≤
      g (j : ℝ) ^ (-a) - g ((j + 1 : ℕ) : ℝ) ^ (-a) := by
  have hg1_pos : 0 < g 1 := hg_pos 1 (by norm_num)
  have hg1_ge1 : 1 ≤ g 1 := rpowKernel_g1_ge_one ha0 g hg1_pos hg_exp
  have hg_j1 : g 1 ≤ g (j : ℝ) :=
    rpowKernel_mono g dg_log hg_pos hg_deriv hdg_pos (by norm_num) (by exact_mod_cast hj)
  have hgj_pos : 0 < g (j : ℝ) := hg_pos _ (Nat.cast_nonneg _)
  have hgj1_pos : 0 < g ((j + 1 : ℕ) : ℝ) := hg_pos _ (Nat.cast_nonneg _)
  have hgj_lt : g (j : ℝ) < g ((j + 1 : ℕ) : ℝ) :=
    rpowKernel_strictMono g dg_log hg_pos hg_deriv hdg_pos (Nat.cast_nonneg _) (by push_cast; linarith)
  have hanti_th (θ₁ θ₂ : ℝ) (h₁ : a ≤ θ₁) (h₁₂ : θ₁ ≤ θ₂) :
      g (j : ℝ) ^ (-θ₂) - g ((j + 1 : ℕ) : ℝ) ^ (-θ₂) ≤
        g (j : ℝ) ^ (-θ₁) - g ((j + 1 : ℕ) : ℝ) ^ (-θ₁) := by
    rcases eq_or_lt_of_le h₁₂ with rfl | hlt
    · exact le_rfl
    · let φ : ℝ → ℝ := fun z => g (j : ℝ) ^ (-z) - g ((j + 1 : ℕ) : ℝ) ^ (-z)
      let dφ : ℝ → ℝ := fun z =>
        (-Real.log (g (j : ℝ))) * g (j : ℝ) ^ (-z) -
          (-Real.log (g ((j + 1 : ℕ) : ℝ))) * g ((j + 1 : ℕ) : ℝ) ^ (-z)
      have hderiv (z : ℝ) (_ : z ∈ Icc θ₁ θ₂) : HasDerivAt φ (dφ z) z := by
        have d1 : HasDerivAt (fun w => g (j : ℝ) ^ (-w))
            (-(Real.log (g (j : ℝ)) * g (j : ℝ) ^ (-z))) z := by
          have h := ((hasDerivAt_id z).neg).const_rpow hgj_pos
          change HasDerivAt (fun w => g (j : ℝ) ^ (-w)) _ z at h
          convert h using 1; simp only [Pi.neg_apply, id_eq]; ring
        have d2 : HasDerivAt (fun w => g ((j + 1 : ℕ) : ℝ) ^ (-w))
            (-(Real.log (g ((j + 1 : ℕ) : ℝ)) * g ((j + 1 : ℕ) : ℝ) ^ (-z))) z := by
          have h := ((hasDerivAt_id z).neg).const_rpow hgj1_pos
          change HasDerivAt (fun w => g ((j + 1 : ℕ) : ℝ) ^ (-w)) _ z at h
          convert h using 1; simp only [Pi.neg_apply, id_eq]; ring
        convert d1.sub d2 using 1
        dsimp only [dφ]; ring
      obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope φ dφ hlt
        (fun z hz => (hderiv z hz).continuousAt.continuousWithinAt)
        (fun z hz => hderiv z ⟨hz.1.le, hz.2.le⟩)
      have hξ_ge : a ≤ ξ := h₁.trans hξ.1.le
      have hx₁_ge1 : 1 / a ≤ Real.log (g 1) := by
        have hexp := Real.log_le_log (Real.exp_pos _) hg_exp
        rw [Real.log_exp, Real.log_rpow hg1_pos] at hexp
        exact (div_le_iff₀ ha0).mpr (by linarith)
      have hlog1 : Real.log (g 1) ≤ Real.log (g (j : ℝ)) := Real.log_le_log hg1_pos hg_j1
      have hlog2 : Real.log (g (j : ℝ)) ≤ Real.log (g ((j + 1 : ℕ) : ℝ)) :=
        Real.log_le_log hgj_pos hgj_lt.le
      have hprod1 : 1 ≤ ξ * Real.log (g (j : ℝ)) := by
        have h1 : 1 / a ≤ Real.log (g (j : ℝ)) := hx₁_ge1.trans hlog1
        have ha_inv : a * (1 / a) = 1 := by field_simp [ha0.ne']
        have h2 : 1 ≤ a * Real.log (g (j : ℝ)) := by
          have hm := mul_le_mul_of_nonneg_left h1 ha0.le
          rwa [ha_inv] at hm
        have h3 : a * Real.log (g (j : ℝ)) ≤ ξ * Real.log (g (j : ℝ)) :=
          mul_le_mul_of_nonneg_right hξ_ge (Real.log_nonneg (hg1_ge1.trans hg_j1))
        linarith
      let ψ : ℝ → ℝ := fun x => x * Real.exp (-ξ * x)
      let dψ : ℝ → ℝ := fun x => (1 - ξ * x) * Real.exp (-ξ * x)
      have hψ_deriv (x : ℝ) : HasDerivAt ψ (dψ x) x := by
        have h1 : HasDerivAt (fun y : ℝ => y) 1 x := hasDerivAt_id x
        have h2 : HasDerivAt (fun y : ℝ => Real.exp (-ξ * y)) (Real.exp (-ξ * x) * (-ξ)) x := by
          have := ((hasDerivAt_id x).const_mul (-ξ)).exp
          simpa using this
        convert h1.mul h2 using 1
        dsimp only [dψ]; ring
      have hψ_le : ψ (Real.log (g ((j + 1 : ℕ) : ℝ))) ≤ ψ (Real.log (g (j : ℝ))) := by
        rcases eq_or_lt_of_le hlog2 with hEq | hlt_x
        · rw [hEq]
        · obtain ⟨η, hη, heq_x⟩ := exists_hasDerivAt_eq_slope ψ dψ hlt_x
            (fun x _ => (hψ_deriv x).continuousAt.continuousWithinAt)
            (fun x _ => hψ_deriv x)
          have hη_ge : 1 ≤ ξ * η := by
            have : 0 < ξ := ha0.trans_le hξ_ge
            nlinarith [hη.1]
          have hdψ_le : dψ η ≤ 0 :=
            mul_nonpos_of_nonpos_of_nonneg (by linarith) (Real.exp_pos _).le
          have hslope : (ψ (Real.log (g ((j + 1 : ℕ) : ℝ))) - ψ (Real.log (g (j : ℝ)))) /
              (Real.log (g ((j + 1 : ℕ) : ℝ)) - Real.log (g (j : ℝ))) ≤ 0 :=
            heq_x.symm ▸ hdψ_le
          rcases div_nonpos_iff.mp hslope with ⟨_, hden⟩ | ⟨hnum, _⟩
          · exact False.elim (by linarith)
          · linarith
      have hψ_eq (u : ℝ) (hu : 0 < u) : ψ (Real.log u) = Real.log u * u ^ (-ξ) := by
        dsimp only [ψ]
        congr 1
        rw [Real.rpow_def_of_pos hu, mul_comm]
      rw [hψ_eq _ hgj_pos, hψ_eq _ hgj1_pos] at hψ_le
      have hdφ_nonpos : dφ ξ ≤ 0 := by
        dsimp only [dφ]
        linarith
      have hslope : (φ θ₂ - φ θ₁) / (θ₂ - θ₁) ≤ 0 := heq.symm ▸ hdφ_nonpos
      rcases div_nonpos_iff.mp hslope with ⟨_, hden⟩ | ⟨hnum, _⟩
      · exact False.elim (by linarith [hlt])
      · dsimp only [φ] at hnum; linarith
  exact ⟨hanti_th θ b hθ.1 hθ.2, hanti_th a θ le_rfl hθ.1⟩

private lemma rpowKernel_deriv {θ : ℝ} (g dg_log : ℝ → ℝ)
    (hg_pos : ∀ t ≥ 0, 0 < g t) (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (t : ℝ) (ht : 0 ≤ t) :
    HasDerivAt (fun x => g x ^ (-θ)) ((-θ) * dg_log t * g t ^ (-θ)) t := by
  have hg' : HasDerivAt (fun x => g x ^ (-θ))
      ((-θ) * g t ^ (-θ - 1) * (g t * dg_log t)) t := by
    have h := HasDerivAt.rpow_const (p := -θ) (hg_deriv t ht) (Or.inl (hg_pos t ht).ne')
    convert h using 1; ring
  convert hg' using 1
  have hgm : g t ^ (-θ - 1) * g t = g t ^ (-θ) := by
    conv_lhs => rhs; rw [← Real.rpow_one (g t)]
    rw [← Real.rpow_add (hg_pos t ht)]
    ring_nf
  calc (-θ) * dg_log t * g t ^ (-θ)
      = (-θ) * dg_log t * (g t ^ (-θ - 1) * g t) := by rw [hgm]
    _ = (-θ) * g t ^ (-θ - 1) * (g t * dg_log t) := by ring

/-- Shared MVT two-sided weight bounds for `mkRpowKernel`:
`θ * dg_log (j + 1) * g (j + 1)^(-θ) ≤ g j ^ (-θ) - g (j + 1)^(-θ) ≤ θ * dg_log j * g j ^ (-θ)`. -/
private theorem rpowKernel_mvt_bounds {θ : ℝ} (hθ : 0 < θ) (g dg_log : ℝ → ℝ)
    (hg_pos : ∀ t ≥ 0, 0 < g t) (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (hdg_pos : ∀ t ≥ 0, 0 < dg_log t)
    (hdg_anti : ∀ t₁ t₂, 0 ≤ t₁ → t₁ ≤ t₂ → dg_log t₂ ≤ dg_log t₁) (j : ℕ) :
    θ * dg_log ((j : ℝ) + 1) * g ((j : ℝ) + 1) ^ (-θ) ≤
      g (j : ℝ) ^ (-θ) - g ((j : ℝ) + 1) ^ (-θ) ∧
    g (j : ℝ) ^ (-θ) - g ((j : ℝ) + 1) ^ (-θ) ≤
      θ * dg_log (j : ℝ) * g (j : ℝ) ^ (-θ) := by
  let ψ : ℝ → ℝ := fun t => g t ^ (-θ)
  let dψ : ℝ → ℝ := fun t => (-θ) * dg_log t * g t ^ (-θ)
  have hderiv (t : ℝ) (ht : 0 ≤ t) : HasDerivAt ψ (dψ t) t :=
    rpowKernel_deriv g dg_log hg_pos hg_deriv t ht
  obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope ψ dψ (by linarith : (j : ℝ) < (j : ℝ) + 1)
    (fun t ht => (hderiv t ((Nat.cast_nonneg j).trans ht.1)).continuousAt.continuousWithinAt)
    (fun t ht => hderiv t ((Nat.cast_nonneg j).trans ht.1.le))
  have hd1 : ((j : ℝ) + 1) - (j : ℝ) = 1 := by ring
  rw [hd1, div_one] at heq
  have hg_mono (t₁ t₂ : ℝ) (ht₁ : 0 ≤ t₁) (hle : t₁ ≤ t₂) : g t₁ ≤ g t₂ :=
    rpowKernel_mono g dg_log hg_pos hg_deriv hdg_pos ht₁ hle
  have h1 : dg_log ((j : ℝ) + 1) ≤ dg_log ξ :=
    hdg_anti ξ ((j : ℝ) + 1) ((Nat.cast_nonneg j).trans hξ.1.le) hξ.2.le
  have h2 : g ((j : ℝ) + 1) ^ (-θ) ≤ g ξ ^ (-θ) :=
    Real.rpow_le_rpow_of_nonpos (hg_pos ξ ((Nat.cast_nonneg j).trans hξ.1.le))
      (hg_mono ξ ((j : ℝ) + 1) ((Nat.cast_nonneg j).trans hξ.1.le) hξ.2.le) (by linarith)
  have h3 : dg_log ξ ≤ dg_log (j : ℝ) := hdg_anti (j : ℝ) ξ (Nat.cast_nonneg j) hξ.1.le
  have h4 : g ξ ^ (-θ) ≤ g (j : ℝ) ^ (-θ) :=
    Real.rpow_le_rpow_of_nonpos (hg_pos (j : ℝ) (Nat.cast_nonneg j))
      (hg_mono (j : ℝ) ξ (Nat.cast_nonneg j) hξ.1.le) (by linarith)
  have hp_lo := mul_le_mul h1 h2 (Real.rpow_pos_of_pos (hg_pos _ (by positivity)) _).le
    (hdg_pos _ ((Nat.cast_nonneg j).trans hξ.1.le)).le
  have hp_hi := mul_le_mul h3 h4 (Real.rpow_pos_of_pos (hg_pos _ ((Nat.cast_nonneg j).trans hξ.1.le)) _).le
    (hdg_pos _ (Nat.cast_nonneg j)).le
  dsimp only [ψ, dψ] at heq
  constructor <;> nlinarith [hθ]

private lemma rpowKernel_weight_antitone {θ : ℝ} (hθ0 : 0 < θ) (g dg_log : ℝ → ℝ)
    (hg_pos : ∀ t ≥ 0, 0 < g t) (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (hdg_pos : ∀ t ≥ 0, 0 < dg_log t)
    (hdg_anti : ∀ t₁ t₂, 0 ≤ t₁ → t₁ ≤ t₂ → dg_log t₂ ≤ dg_log t₁)
    {i j : ℕ} (hij : i ≤ j) :
    g (j : ℝ) ^ (-θ) - g ((j + 1 : ℕ) : ℝ) ^ (-θ) ≤
      g (i : ℝ) ^ (-θ) - g ((i + 1 : ℕ) : ℝ) ^ (-θ) := by
  induction hij with
  | refl => exact le_rfl
  | @step m _ ih =>
    have h1 := (rpowKernel_mvt_bounds hθ0 g dg_log hg_pos hg_deriv hdg_pos hdg_anti m).1
    have h2 := (rpowKernel_mvt_bounds hθ0 g dg_log hg_pos hg_deriv hdg_pos hdg_anti (m + 1)).2
    have hcast1 : ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 := by push_cast; ring
    have hcast2 : ((m + 1 + 1 : ℕ) : ℝ) = ((m + 1 : ℕ) : ℝ) + 1 := by push_cast; ring
    rw [← hcast1] at h1
    rw [hcast2]
    linarith

/-- Shared `KernelFamily` constructor for tail profiles `S θ j = (g j) ^ (-θ)` where
`g 0 = 1`, `dg_log = (log ∘ g)' > 0` is antitone on `[0, ∞)`, `g → +∞`, and `exp 1 ≤ g 1 ^ a`. -/
private noncomputable def mkRpowKernel {a b : ℝ} (ha0 : 0 < a) (hab : a < b)
    (g dg_log : ℝ → ℝ)
    (hg0 : g 0 = 1)
    (hg_pos : ∀ t ≥ 0, 0 < g t)
    (hg_deriv : ∀ t ≥ 0, HasDerivAt g (g t * dg_log t) t)
    (hdg_pos : ∀ t ≥ 0, 0 < dg_log t)
    (hdg_anti : ∀ t₁ t₂, 0 ≤ t₁ → t₁ ≤ t₂ → dg_log t₂ ≤ dg_log t₁)
    (hg_tendsto : Tendsto g atTop atTop)
    (hg_exp : Real.exp 1 ≤ g 1 ^ a) : KernelFamily a b where
  k := 1
  hk := le_rfl
  hab := hab
  S θ j := g (j : ℝ) ^ (-θ)
  S_zero θ _ := by simp [hg0]
  S_antitone_age θ hθ i j hij :=
    Real.rpow_le_rpow_of_nonpos (hg_pos i (Nat.cast_nonneg _))
      (rpowKernel_mono g dg_log hg_pos hg_deriv hdg_pos (Nat.cast_nonneg _) (Nat.cast_le.mpr hij))
      (by linarith [hθ.1])
  S_nonneg θ _ j := (Real.rpow_pos_of_pos (hg_pos j (Nat.cast_nonneg _)) _).le
  S_tendsto θ hθ :=
    (tendsto_rpow_neg_atTop (ha0.trans_le hθ.1)).comp (hg_tendsto.comp tendsto_natCast_atTop_atTop)
  below_cross j hj θ hθ := by
    have hj0 : j = 0 := by omega
    subst hj0
    simp only [Nat.cast_zero, hg0, Real.one_rpow, zero_add, Nat.cast_one]
    have hg1_gt1 := rpowKernel_g1_ge_one ha0 g (hg_pos 1 (by norm_num)) hg_exp
    have h1 := Real.rpow_le_rpow_of_exponent_le hg1_gt1 (by linarith [hθ.1] : -θ ≤ -a)
    have h2 := Real.rpow_le_rpow_of_exponent_le hg1_gt1 (by linarith [hθ.2] : -b ≤ -θ)
    exact ⟨by linarith, by linarith⟩
  above_cross j hj θ hθ :=
    rpowKernel_above_cross ha0 g dg_log hg_pos hg_deriv hdg_pos hg_exp j hj hθ
  weight_antitone_a _ _ _ hij :=
    rpowKernel_weight_antitone ha0 g dg_log hg_pos hg_deriv hdg_pos hdg_anti hij
  weight_antitone_b _ _ _ hij :=
    rpowKernel_weight_antitone (ha0.trans hab) g dg_log hg_pos hg_deriv hdg_pos hdg_anti hij

/-! #### 3a. Critical-line subcritical log-power kernel `logPowerSub` -/

private noncomputable def uSub (γ t : ℝ) : ℝ :=
  (t + 1) * (Real.log (Real.exp (max 4 (4 * γ)) + t) / max 4 (4 * γ)) ^ (-γ)

private noncomputable def sSub (γ t : ℝ) : ℝ :=
  1 / (t + 1) - γ / ((Real.exp (max 4 (4 * γ)) + t) * Real.log (Real.exp (max 4 (4 * γ)) + t))

private lemma log_B_ge {γ : ℝ} (t : ℝ) (ht : 0 ≤ t) :
    max 4 (4 * γ) ≤ Real.log (Real.exp (max 4 (4 * γ)) + t) := by
  calc max 4 (4 * γ)
      = Real.log (Real.exp (max 4 (4 * γ))) := (Real.log_exp _).symm
    _ ≤ Real.log (Real.exp (max 4 (4 * γ)) + t) := Real.log_le_log (Real.exp_pos _) (by linarith)

private lemma B_add_pos {γ : ℝ} (t : ℝ) (ht : 0 ≤ t) :
    0 < Real.exp (max 4 (4 * γ)) + t := by positivity

private lemma uSub_zero (γ : ℝ) : uSub γ 0 = 1 := by
  have hM : max 4 (4 * γ) ≠ 0 := (lt_max_iff.mpr (Or.inl (by norm_num))).ne'
  simp [uSub, Real.log_exp, div_self hM]

private lemma uSub_pos {γ : ℝ} (t : ℝ) (ht : 0 ≤ t) : 0 < uSub γ t := by
  unfold uSub
  have hL : 0 < Real.log (Real.exp (max 4 (4 * γ)) + t) / max 4 (4 * γ) := by
    have h1 := log_B_ge (γ := γ) t ht
    have h2 : (0 : ℝ) < max 4 (4 * γ) := lt_max_iff.mpr (Or.inl (by norm_num))
    exact div_pos (h2.trans_le h1) h2
  exact mul_pos (by linarith) (Real.rpow_pos_of_pos hL _)

private lemma sSub_bounds {γ : ℝ} (hγ : 0 < γ) (t : ℝ) (ht : 0 ≤ t) :
    3 / (4 * (t + 1)) ≤ sSub γ t ∧ sSub γ t ≤ 1 / (t + 1) := by
  have hB_ge_exp4 : Real.exp 4 ≤ Real.exp (max 4 (4 * γ)) :=
    Real.exp_le_exp.mpr (le_max_left _ _)
  have hexp4_ge1 : (1 : ℝ) ≤ Real.exp 4 := by
    have := Real.add_one_le_exp (4 : ℝ)
    linarith
  have hBt : t + 1 ≤ Real.exp (max 4 (4 * γ)) + t := by linarith
  have hlog_ge : 4 * γ ≤ Real.log (Real.exp (max 4 (4 * γ)) + t) :=
    (le_max_right 4 (4 * γ)).trans (log_B_ge t ht)
  have hlog_pos : 0 < Real.log (Real.exp (max 4 (4 * γ)) + t) :=
    lt_of_lt_of_le (by linarith) hlog_ge
  have hden : 4 * γ * (t + 1) ≤ (Real.exp (max 4 (4 * γ)) + t) * Real.log (Real.exp (max 4 (4 * γ)) + t) := by
    have hm := mul_le_mul hlog_ge hBt (by positivity) (by linarith)
    nlinarith
  have hfrac : γ / ((Real.exp (max 4 (4 * γ)) + t) * Real.log (Real.exp (max 4 (4 * γ)) + t)) ≤
      1 / (4 * (t + 1)) := by
    rw [div_le_div_iff₀ (mul_pos (by linarith) hlog_pos) (by positivity)]
    nlinarith [hγ]
  have hfrac_nn : 0 ≤ γ / ((Real.exp (max 4 (4 * γ)) + t) * Real.log (Real.exp (max 4 (4 * γ)) + t)) :=
    div_nonneg hγ.le (mul_nonneg (by linarith) hlog_pos.le)
  have h14 : 1 / (t + 1) - 1 / (4 * (t + 1)) = 3 / (4 * (t + 1)) := by
    field_simp [show t + 1 ≠ 0 by positivity]; ring
  unfold sSub
  constructor <;> linarith

private lemma sSub_antitone {γ : ℝ} (hγ : 0 < γ) (t₁ t₂ : ℝ) (ht₁ : 0 ≤ t₁) (hle : t₁ ≤ t₂) :
    sSub γ t₂ ≤ sSub γ t₁ := by
  let B := Real.exp (max 4 (4 * γ))
  have hB1 : 1 ≤ B := by
    have h4 := Real.add_one_le_exp (4 : ℝ)
    have hB : Real.exp 4 ≤ B := Real.exp_le_exp.mpr (le_max_left _ _)
    linarith
  have hBt₁ : t₁ + 1 ≤ B + t₁ := by linarith
  have hBt₂ : t₂ + 1 ≤ B + t₂ := by linarith
  have hBt₁_pos : 0 < B + t₁ := by linarith
  have hBt₂_pos : 0 < B + t₂ := by linarith
  have ht₁1_pos : 0 < t₁ + 1 := by linarith
  have ht₂1_pos : 0 < t₂ + 1 := by linarith
  have hL₁ : 4 * γ ≤ Real.log (B + t₁) := (le_max_right 4 (4 * γ)).trans (log_B_ge t₁ ht₁)
  have hL₂ : 4 * γ ≤ Real.log (B + t₂) := (le_max_right 4 (4 * γ)).trans (log_B_ge t₂ (ht₁.trans hle))
  have hL₁_4 : 4 ≤ Real.log (B + t₁) := (le_max_left 4 (4 * γ)).trans (log_B_ge t₁ ht₁)
  have hL₂_4 : 4 ≤ Real.log (B + t₂) := (le_max_left 4 (4 * γ)).trans (log_B_ge t₂ (ht₁.trans hle))
  have hL₁_pos : 0 < Real.log (B + t₁) := by linarith
  have hL₂_pos : 0 < Real.log (B + t₂) := by linarith
  have hL₁_le_L₂ : Real.log (B + t₁) ≤ Real.log (B + t₂) :=
    Real.log_le_log hBt₁_pos (by linarith)
  have hlog_diff : Real.log (B + t₂) - Real.log (B + t₁) ≤ (t₂ - t₁) / (B + t₁) := by
    rw [← Real.log_div hBt₂_pos.ne' hBt₁_pos.ne']
    have h1 := Real.log_le_sub_one_of_pos (div_pos hBt₂_pos hBt₁_pos)
    refine h1.trans_eq ?_
    field_simp [hBt₁_pos.ne']
    ring
  have hdiff_t : 1 / ((B + t₁) * Real.log (B + t₁)) - 1 / ((B + t₂) * Real.log (B + t₂)) =
      (t₂ - t₁) / ((B + t₁) * (B + t₂) * Real.log (B + t₁)) +
        (Real.log (B + t₂) - Real.log (B + t₁)) / ((B + t₂) * Real.log (B + t₁) * Real.log (B + t₂)) := by
    field_simp [hBt₁_pos.ne', hBt₂_pos.ne', hL₁_pos.ne', hL₂_pos.ne']
    ring
  have hterm1 : γ * ((t₂ - t₁) / ((B + t₁) * (B + t₂) * Real.log (B + t₁))) ≤
      (1 / 4) * ((t₂ - t₁) / ((t₁ + 1) * (t₂ + 1))) := by
    have hp : (t₁ + 1) * (t₂ + 1) ≤ (B + t₁) * (B + t₂) :=
      mul_le_mul hBt₁ hBt₂ ht₂1_pos.le hBt₁_pos.le
    have hpL : 4 * γ * ((t₁ + 1) * (t₂ + 1)) ≤ (B + t₁) * (B + t₂) * Real.log (B + t₁) := by
      have hm := mul_le_mul hp hL₁ (by positivity : 0 ≤ 4 * γ) (mul_nonneg hBt₁_pos.le hBt₂_pos.le)
      linarith
    have hd_pos1 : 0 < (B + t₁) * (B + t₂) * Real.log (B + t₁) := by positivity
    have hd_pos2 : 0 < 4 * ((t₁ + 1) * (t₂ + 1)) := by positivity
    have hmid : (γ * (t₂ - t₁)) / ((B + t₁) * (B + t₂) * Real.log (B + t₁)) ≤
        (t₂ - t₁) / (4 * ((t₁ + 1) * (t₂ + 1))) := by
      rw [div_le_div_iff₀ hd_pos1 hd_pos2]
      have : γ * (t₂ - t₁) * (4 * ((t₁ + 1) * (t₂ + 1))) =
          (t₂ - t₁) * (4 * γ * ((t₁ + 1) * (t₂ + 1))) := by ring
      rw [this]
      exact mul_le_mul_of_nonneg_left hpL (sub_nonneg.mpr hle)
    calc γ * ((t₂ - t₁) / ((B + t₁) * (B + t₂) * Real.log (B + t₁)))
        = (γ * (t₂ - t₁)) / ((B + t₁) * (B + t₂) * Real.log (B + t₁)) := by ring
      _ ≤ (t₂ - t₁) / (4 * ((t₁ + 1) * (t₂ + 1))) := hmid
      _ = (1 / 4) * ((t₂ - t₁) / ((t₁ + 1) * (t₂ + 1))) := by
        field_simp [ht₁1_pos.ne', ht₂1_pos.ne']
  have hterm2 : γ * ((Real.log (B + t₂) - Real.log (B + t₁)) /
      ((B + t₂) * Real.log (B + t₁) * Real.log (B + t₂))) ≤
      (1 / 16) * ((t₂ - t₁) / ((t₁ + 1) * (t₂ + 1))) := by
    have hden_pos : 0 < (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂) := by positivity
    have hnum_le : (Real.log (B + t₂) - Real.log (B + t₁)) /
        ((B + t₂) * Real.log (B + t₁) * Real.log (B + t₂)) ≤
        (t₂ - t₁) / ((B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂)) := by
      have hdiv := div_le_div_of_nonneg_right hlog_diff hden_pos.le
      refine hdiv.trans_eq ?_
      field_simp [hBt₁_pos.ne', hBt₂_pos.ne', hL₁_pos.ne', hL₂_pos.ne']
    have hden : 16 * γ * ((t₁ + 1) * (t₂ + 1)) ≤ (B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂) := by
      have hp : (t₁ + 1) * (t₂ + 1) ≤ (B + t₁) * (B + t₂) :=
        mul_le_mul hBt₁ hBt₂ ht₂1_pos.le hBt₁_pos.le
      have hlogp : 4 * γ * 4 ≤ Real.log (B + t₁) * Real.log (B + t₂) :=
        mul_le_mul hL₁ hL₂_4 (by norm_num) hL₁_pos.le
      have hpL := mul_le_mul hp hlogp (by positivity) (mul_nonneg hBt₁_pos.le hBt₂_pos.le)
      linarith
    have hd1 : 0 < (B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂) := by positivity
    have hd2 : 0 < 16 * ((t₁ + 1) * (t₂ + 1)) := by positivity
    have hmid : (γ * (t₂ - t₁)) / ((B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂)) ≤
        (t₂ - t₁) / (16 * ((t₁ + 1) * (t₂ + 1))) := by
      rw [div_le_div_iff₀ hd1 hd2]
      have : γ * (t₂ - t₁) * (16 * ((t₁ + 1) * (t₂ + 1))) =
          (t₂ - t₁) * (16 * γ * ((t₁ + 1) * (t₂ + 1))) := by ring
      rw [this]
      exact mul_le_mul_of_nonneg_left hden (sub_nonneg.mpr hle)
    have hprod : γ * ((t₂ - t₁) / ((B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂))) ≤
        (1 / 16) * ((t₂ - t₁) / ((t₁ + 1) * (t₂ + 1))) := by
      calc γ * ((t₂ - t₁) / ((B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂)))
          = (γ * (t₂ - t₁)) / ((B + t₁) * (B + t₂) * Real.log (B + t₁) * Real.log (B + t₂)) := by ring
        _ ≤ (t₂ - t₁) / (16 * ((t₁ + 1) * (t₂ + 1))) := hmid
        _ = (1 / 16) * ((t₂ - t₁) / ((t₁ + 1) * (t₂ + 1))) := by
          field_simp [ht₁1_pos.ne', ht₂1_pos.ne']
    exact (mul_le_mul_of_nonneg_left hnum_le hγ.le).trans hprod
  have hsub_t : 1 / (t₁ + 1) - 1 / (t₂ + 1) = (t₂ - t₁) / ((t₁ + 1) * (t₂ + 1)) := by
    field_simp [ht₁1_pos.ne', ht₂1_pos.ne']
    ring
  unfold sSub
  change 1 / (t₂ + 1) - γ / ((B + t₂) * Real.log (B + t₂)) ≤
    1 / (t₁ + 1) - γ / ((B + t₁) * Real.log (B + t₁))
  have hrew : γ / ((B + t₁) * Real.log (B + t₁)) - γ / ((B + t₂) * Real.log (B + t₂)) =
      γ * (1 / ((B + t₁) * Real.log (B + t₁)) - 1 / ((B + t₂) * Real.log (B + t₂))) := by ring
  have hq_nn : 0 ≤ (t₂ - t₁) / ((t₁ + 1) * (t₂ + 1)) := by positivity
  rw [hdiff_t, mul_add] at hrew
  linarith

private lemma uSub_deriv {γ : ℝ} (t : ℝ) (ht : 0 ≤ t) :
    HasDerivAt (uSub γ) (uSub γ t * sSub γ t) t := by
  let M := max 4 (4 * γ)
  let B := Real.exp M
  have hM : 0 < M := lt_max_iff.mpr (Or.inl (by norm_num))
  have hBt : 0 < B + t := by positivity
  have hlogBt : M ≤ Real.log (B + t) := log_B_ge t ht
  have hlogBt_pos : 0 < Real.log (B + t) := hM.trans_le hlogBt
  have hL : 0 < Real.log (B + t) / M := div_pos hlogBt_pos hM
  have d1 : HasDerivAt (fun x : ℝ => x + 1) 1 t := (hasDerivAt_id t).add_const 1
  have dlog : HasDerivAt (fun x : ℝ => Real.log (B + x) / M) ((1 / (B + t)) / M) t := by
    have hadd : HasDerivAt (fun x : ℝ => B + x) 1 t := (hasDerivAt_id t).const_add B
    simpa [div_eq_mul_inv] using (hadd.log hBt.ne').div_const M
  have dp : HasDerivAt (fun x : ℝ => (Real.log (B + x) / M) ^ (-γ))
      ((-γ) * (Real.log (B + t) / M) ^ (-γ - 1) * ((1 / (B + t)) / M)) t := by
    have h := dlog.rpow_const (p := -γ) (Or.inl hL.ne')
    convert h using 1; ring
  refine (d1.mul dp).congr_deriv ?_
  have hrl : (Real.log (B + t) / M) ^ (-γ - 1) = (Real.log (B + t) / M) ^ (-γ) / (Real.log (B + t) / M) := by
    rw [Real.rpow_sub hL, Real.rpow_one]
  change 1 * (Real.log (B + t) / M) ^ (-γ) +
      (t + 1) * ((-γ) * (Real.log (B + t) / M) ^ (-γ - 1) * (1 / (B + t) / M)) =
    uSub γ t * sSub γ t
  unfold uSub sSub
  rw [show max 4 (4 * γ) = M by rfl, show Real.exp M = B by rfl, hrl]
  have h1 : t + 1 ≠ 0 := by positivity
  field_simp [h1, hBt.ne', hlogBt_pos.ne', hM.ne']
  ring

private lemma uSub_tendsto {γ : ℝ} (hγ : 0 < γ) : Tendsto (uSub γ) atTop atTop := by
  let M := max 4 (4 * γ)
  let B := Real.exp M
  have hM : 0 < M := lt_max_iff.mpr (Or.inl (by norm_num))
  have hB : 0 < B := Real.exp_pos M
  let C : ℝ := (M / (2 * γ)) ^ γ * (2 : ℝ) ^ (-1 / 2 : ℝ)
  have hC : 0 < C := by positivity
  have hsqrt : Tendsto (fun t : ℝ => C * (t + 1) ^ (1 / 2 : ℝ)) atTop atTop :=
    ((tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 2)).comp
      (tendsto_atTop_add_const_right _ 1 tendsto_id)).const_mul_atTop hC
  refine tendsto_atTop_mono' atTop ?_ hsqrt
  filter_upwards [eventually_ge_atTop (max B 1)] with t ht
  have htB : B ≤ t := (le_max_left ..).trans ht
  have ht1 : 1 ≤ t := (le_max_right ..).trans ht
  have ht0 : 0 ≤ t := by linarith
  have hBt_ge : 1 ≤ B + t := by linarith [Real.add_one_le_exp M]
  have hBt_pos : 0 < B + t := by positivity
  have hpow_pos : 0 < (B + t) ^ (1 / (2 * γ)) := Real.rpow_pos_of_pos hBt_pos _
  have hlog_pow : Real.log ((B + t) ^ (1 / (2 * γ))) ≤ (B + t) ^ (1 / (2 * γ)) := by
    linarith [Real.log_le_sub_one_of_pos hpow_pos]
  rw [Real.log_rpow hBt_pos] at hlog_pow
  have hlog_le : Real.log (B + t) ≤ (2 * γ) * (B + t) ^ (1 / (2 * γ)) := by
    have hmul := mul_le_mul_of_nonneg_left hlog_pow (by positivity : 0 ≤ 2 * γ)
    rw [← mul_assoc, mul_one_div_cancel (by positivity : 2 * γ ≠ 0), one_mul] at hmul
    exact hmul
  have hL_pos : 0 < Real.log (B + t) / M := by
    have := log_B_ge (γ := γ) t ht0
    exact div_pos (hM.trans_le this) hM
  have hdiv_le : Real.log (B + t) / M ≤ (2 * γ / M) * (B + t) ^ (1 / (2 * γ)) := by
    rw [div_le_iff₀ hM]
    calc Real.log (B + t) ≤ (2 * γ) * (B + t) ^ (1 / (2 * γ)) := hlog_le
      _ = (2 * γ / M) * (B + t) ^ (1 / (2 * γ)) * M := by field_simp [hM.ne']
  have hrpow1 : ((2 * γ / M) * (B + t) ^ (1 / (2 * γ))) ^ (-γ) ≤ (Real.log (B + t) / M) ^ (-γ) :=
    Real.rpow_le_rpow_of_nonpos hL_pos hdiv_le (by linarith)
  have hpow_simp : ((2 * γ / M) * (B + t) ^ (1 / (2 * γ))) ^ (-γ) =
      (M / (2 * γ)) ^ γ * (B + t) ^ (-1 / 2 : ℝ) := by
    rw [Real.mul_rpow (by positivity) hpow_pos.le, ← Real.rpow_mul hBt_pos.le]
    have hexp : (1 / (2 * γ)) * (-γ) = (-1 / 2 : ℝ) := by field_simp [hγ.ne']
    rw [hexp, Real.rpow_neg (by positivity)]
    congr 1
    symm
    apply eq_inv_of_mul_eq_one_left
    rw [← Real.mul_rpow (by positivity) (by positivity)]
    have hmul1 : (M / (2 * γ)) * (2 * γ / M) = 1 := by field_simp [hγ.ne', hM.ne']
    rw [hmul1, Real.one_rpow]
  rw [hpow_simp] at hrpow1
  have hBt_2t : B + t ≤ 2 * (t + 1) := by linarith
  have hpow2 : (2 * (t + 1)) ^ (-1 / 2 : ℝ) ≤ (B + t) ^ (-1 / 2 : ℝ) :=
    Real.rpow_le_rpow_of_nonpos hBt_pos hBt_2t (by norm_num)
  rw [Real.mul_rpow (by norm_num) (by positivity)] at hpow2
  have ht1_half : (t + 1) * (t + 1) ^ (-1 / 2 : ℝ) = (t + 1) ^ (1 / 2 : ℝ) := by
    conv_lhs => lhs; rw [← Real.rpow_one (t + 1)]
    rw [← Real.rpow_add (by positivity)]
    norm_num
  have hmain : C * ((t + 1) ^ (1 / 2 : ℝ)) ≤
      (t + 1) * ((M / (2 * γ)) ^ γ * (B + t) ^ (-1 / 2 : ℝ)) := by
    dsimp only [C]
    calc (M / (2 * γ)) ^ γ * (2 : ℝ) ^ (-1 / 2 : ℝ) * (t + 1) ^ (1 / 2 : ℝ)
        = (t + 1) * ((M / (2 * γ)) ^ γ * ((2 : ℝ) ^ (-1 / 2 : ℝ) * (t + 1) ^ (-1 / 2 : ℝ))) := by
          rw [← ht1_half]; ring
      _ ≤ (t + 1) * ((M / (2 * γ)) ^ γ * (B + t) ^ (-1 / 2 : ℝ)) := by
          refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hpow2 (by positivity)) (by positivity)
  have hfin : (t + 1) * ((M / (2 * γ)) ^ γ * (B + t) ^ (-1 / 2 : ℝ)) ≤ uSub γ t := by
    unfold uSub
    exact mul_le_mul_of_nonneg_left hrpow1 (by positivity)
  exact hmain.trans hfin

noncomputable def logPowerSub {γ a : ℝ} (hγ : 0 < γ) (ha : 4 ≤ a) : KernelFamily a (a + 1) :=
  mkRpowKernel (by linarith) (by linarith) (uSub γ) (sSub γ)
    (uSub_zero γ)
    (fun t ht => uSub_pos t ht)
    (fun t ht => uSub_deriv t ht)
    (fun t ht => (lt_of_lt_of_le (by positivity) (sSub_bounds hγ t ht).1))
    (fun t₁ t₂ ht₁ hle => sSub_antitone hγ t₁ t₂ ht₁ hle)
    (uSub_tendsto hγ)
    (by
      let M := max 4 (4 * γ)
      let B := Real.exp M
      have hM : 4 ≤ M := le_max_left _ _
      have hMγ : 4 * γ ≤ M := le_max_right _ _
      have hB_ge5 : 5 ≤ B := by
        have := Real.add_one_le_exp M
        linarith
      have hlog1 : Real.log (B + 1) - Real.log B ≤ 1 / B := by
        rw [← Real.log_div (by positivity) (by positivity)]
        have h := Real.log_le_sub_one_of_pos (div_pos (by positivity : 0 < B + 1) (Real.exp_pos M))
        refine h.trans_eq ?_
        field_simp [(Real.exp_pos M).ne']
        ring
      have hrat_le : Real.log (B + 1) / M ≤ Real.exp (1 / (B * M)) := by
        have hlogB : Real.log B = M := Real.log_exp M
        have h1 : Real.log (B + 1) / M ≤ 1 + 1 / (B * M) := by
          rw [div_le_iff₀ (by linarith)]
          have : Real.log (B + 1) ≤ M + 1 / B := by linarith [hlogB ▸ hlog1]
          calc Real.log (B + 1) ≤ M + 1 / B := this
            _ = (1 + 1 / (B * M)) * M := by field_simp [show B ≠ 0 by positivity, show M ≠ 0 by linarith]
        exact h1.trans (by linarith [Real.add_one_le_exp (1 / (B * M))])
      have hrpow_ge : Real.exp (-1 / 4) ≤ (Real.log (B + 1) / M) ^ (-γ) := by
        have hL_pos : 0 < Real.log (B + 1) / M := by
          have := log_B_ge (γ := γ) 1 (by norm_num)
          exact div_pos (by linarith) (by linarith)
        have h1 := Real.rpow_le_rpow_of_nonpos hL_pos hrat_le (by linarith : -γ ≤ 0)
        rw [← Real.exp_mul, mul_comm, neg_mul] at h1
        have hsmall : γ / (B * M) ≤ 1 / 4 := by
          rw [div_le_div_iff₀ (by positivity) (by norm_num)]
          nlinarith [hB_ge5, hMγ, hγ]
        have h2 : Real.exp (-1 / 4) ≤ Real.exp (-(γ * (1 / (B * M)))) := by
          apply Real.exp_le_exp.mpr
          rw [show γ * (1 / (B * M)) = γ / (B * M) by ring]
          linarith
        exact h2.trans h1
      have h34 : 3 / 4 ≤ Real.exp (-1 / 4) := by linarith [Real.add_one_le_exp (-1 / 4 : ℝ)]
      have hu1 : (3 / 2 : ℝ) ≤ uSub γ 1 := by
        dsimp only [uSub]
        linarith
      have hp4 : (81 / 16 : ℝ) ≤ uSub γ 1 ^ (4 : ℝ) := by
        have h := Real.rpow_le_rpow (by norm_num) hu1 (by norm_num : (0 : ℝ) ≤ 4)
        have hval : (3 / 2 : ℝ) ^ (4 : ℝ) = 81 / 16 := by
          rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
          norm_num
        linarith
      have hpa : uSub γ 1 ^ (4 : ℝ) ≤ uSub γ 1 ^ a :=
        Real.rpow_le_rpow_of_exponent_le (by linarith) ha
      linarith [Real.exp_one_lt_d9])

/-- Critical-line subcritical clocked lower bound: for `logPowerSub γ a` (`γ > 0`, `4 ≤ a`),
any clocked predictor accurate at `δ ∈ (0, δ₀)` needs `Ω((ln (1/δ))^γ)` states. -/
theorem logPowerSub_polylog_lower {γ a : ℝ} (hγ : 0 < γ) (ha : 4 ≤ a) :
    let K := logPowerSub hγ ha
    ∃ (c δ₀ : ℝ), 0 < c ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀, ∀ {K_st : ℕ} (A : Clocked (Fin K_st) Bool ℝ),
        (∀ w, K.Accurate δ w (output A id w)) →
          c * (-Real.log δ) ^ γ ≤ (K_st : ℝ) := by
  intro K
  let M := max 4 (4 * γ)
  let B := Real.exp M
  have hM_pos : 0 < M := lt_max_iff.mpr (Or.inl (by norm_num))
  have ha0 : 0 < a := by linarith
  have hb0 : 0 < a + 1 := by linarith
  let c₁ : ℝ := (a + 1) * (3 / 16) * (2 : ℝ) ^ (-a - 1)
  have hc₁_pos : 0 < c₁ := by positivity
  let coef : ℝ := (1 / 2) * (c₁ / 12) ^ (1 / (a + 1))
  have hcoef_pos : 0 < coef := by positivity
  let thres1 : ℝ := c₁ / (12 * (max 8 (4 * B)) ^ (a + 1))
  let thres2 : ℝ := coef ^ (2 * (a + 1))
  let δ₀ : ℝ := min (1 / 2) (min thres1 thres2)
  have hδ₀_pos : 0 < δ₀ := by positivity
  let cOut : ℝ := (c₁ / (32 * a)) * (1 / (2 * (a + 1) * M)) ^ γ
  refine ⟨cOut, δ₀, by positivity, hδ₀_pos, fun δ hδ K_st A safe => ?_⟩
  have hδ_pos : 0 < δ := hδ.1
  have hδ_lt_half : δ < 1 / 2 := hδ.2.trans_le (min_le_left ..)
  have hδ_lt1 : δ < thres1 := hδ.2.trans_le ((min_le_right ..).trans (min_le_left ..))
  have hδ_le2 : δ ≤ thres2 := (hδ.2.trans_le ((min_le_right ..).trans (min_le_right ..))).le
  let R : ℝ := (c₁ / (12 * δ)) ^ (1 / (a + 1))
  have hR_pow : R ^ (a + 1) = c₁ / (12 * δ) := by
    dsimp only [R]
    rw [← Real.rpow_mul (by positivity), one_div_mul_cancel hb0.ne', Real.rpow_one]
  have hR_gt : max 8 (4 * B) < R := by
    have hpow : (max 8 (4 * B)) ^ (a + 1) < c₁ / (12 * δ) := by
      rw [lt_div_iff₀ (by positivity)]
      have h1 := (lt_div_iff₀ (by positivity : 0 < 12 * (max 8 (4 * B)) ^ (a + 1))).mp hδ_lt1
      nlinarith
    have hrp := Real.rpow_lt_rpow (by positivity) hpow (by positivity : 0 < 1 / (a + 1))
    rwa [← Real.rpow_mul (by positivity), mul_one_div_cancel hb0.ne', Real.rpow_one] at hrp
  have hR_gt8 : 8 < R := (le_max_left ..).trans_lt hR_gt
  have hR_gtB : 4 * B < R := (le_max_right ..).trans_lt hR_gt
  let N₀ : ℕ := Nat.floor R
  have hN₀_ge8 : 8 ≤ N₀ := Nat.le_floor hR_gt8.le
  let n : ℕ := N₀ - 2
  have hn_pos : 0 < n := by omega
  have hn2_le : (n + 2 : ℝ) ≤ R := by
    have hcast : (n : ℝ) + 2 = (N₀ : ℝ) := by exact_mod_cast (by omega : n + 2 = N₀)
    rw [hcast]
    exact Nat.floor_le (by positivity)
  have hwt_lo : (a + 1) * sSub γ ((2 * n + 1 : ℕ) : ℝ) * uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤
      K.weight (a + 1) (2 * n) := by
    have hm := (rpowKernel_mvt_bounds hb0 (uSub γ) (sSub γ)
      (fun t ht => uSub_pos t ht) (fun t ht => uSub_deriv t ht)
      (fun t ht => lt_of_lt_of_le (by positivity) (sSub_bounds hγ t ht).1)
      (fun t₁ t₂ ht₁ hle => sSub_antitone hγ t₁ t₂ ht₁ hle) (2 * n)).1
    have hpush : ((2 * n : ℕ) : ℝ) + 1 = ((2 * n + 1 : ℕ) : ℝ) := by push_cast; ring
    rw [hpush, show (-(a + 1) : ℝ) = -a - 1 by ring] at hm
    change (a + 1) * sSub γ ((2 * n + 1 : ℕ) : ℝ) * uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤
      uSub γ ((2 * n : ℕ) : ℝ) ^ (-(a + 1)) - uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-(a + 1))
    rw [show (-(a + 1) : ℝ) = -a - 1 by ring]
    exact hm
  have hs_lo : 3 / (8 * ((n : ℝ) + 1)) ≤ sSub γ ((2 * n + 1 : ℕ) : ℝ) := by
    have hb := (sSub_bounds hγ ((2 * n + 1 : ℕ) : ℝ) (Nat.cast_nonneg _)).1
    have hden : ((2 * n + 1 : ℕ) : ℝ) + 1 = 2 * ((n : ℝ) + 1) := by push_cast; ring
    rw [hden, show 4 * (2 * ((n : ℝ) + 1)) = 8 * ((n : ℝ) + 1) by ring] at hb
    exact hb
  have hu_le : uSub γ ((2 * n + 1 : ℕ) : ℝ) ≤ 2 * uSub γ ((n + 1 : ℕ) : ℝ) := by
    unfold uSub
    have hlog_le : Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) ≤
        Real.log (Real.exp M + ((2 * n + 1 : ℕ) : ℝ)) :=
      Real.log_le_log (by positivity) (by push_cast; linarith)
    have hL1 : 0 < Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M := by
      have h1 : M ≤ Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) :=
        log_B_ge (γ := γ) ((n + 1 : ℕ) : ℝ) (Nat.cast_nonneg _)
      exact div_pos (hM_pos.trans_le h1) hM_pos
    have hrpow : (Real.log (Real.exp M + ((2 * n + 1 : ℕ) : ℝ)) / M) ^ (-γ) ≤
        (Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M) ^ (-γ) :=
      Real.rpow_le_rpow_of_nonpos hL1 (div_le_div_of_nonneg_right hlog_le hM_pos.le) (by linarith)
    have hrpow_nn : 0 ≤ (Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M) ^ (-γ) :=
      Real.rpow_nonneg hL1.le _
    have hL2_pos : 0 < Real.log (Real.exp M + ((2 * n + 1 : ℕ) : ℝ)) / M :=
      div_pos (hM_pos.trans_le (log_B_ge (γ := γ) _ (Nat.cast_nonneg _))) hM_pos
    have hlin : ((2 * n + 1 : ℕ) : ℝ) + 1 ≤ 2 * (((n + 1 : ℕ) : ℝ) + 1) := by push_cast; linarith
    have hm := mul_le_mul hlin hrpow (Real.rpow_nonneg hL2_pos.le _) (by positivity)
    linarith
  have hu_pow_ge : (2 : ℝ) ^ (-a - 1) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤
      uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-a - 1) := by
    have hu1_pos : 0 < uSub γ ((n + 1 : ℕ) : ℝ) := uSub_pos _ (Nat.cast_nonneg _)
    have h : (2 * uSub γ ((n + 1 : ℕ) : ℝ)) ^ (-a - 1) ≤
        uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-a - 1) :=
      Real.rpow_le_rpow_of_nonpos (uSub_pos _ (Nat.cast_nonneg _)) hu_le (by linarith)
    rw [Real.mul_rpow (by norm_num) hu1_pos.le] at h
    exact h
  have hn_half : (1 / 2 : ℝ) * ((n : ℝ) + 1) ≤ (n : ℝ) := by
    have hn1 : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn_pos
    linarith
  have hLHS_wt : c₁ * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤ (n : ℝ) * K.weight (a + 1) (2 * n) := by
    have hn_wt : (n : ℝ) * (3 / (8 * ((n : ℝ) + 1))) ≥ 3 / 16 := by
      have hn1_pos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
      rw [ge_iff_le, mul_div_assoc', le_div_iff₀ (by positivity)]
      linarith [hn_half]
    have h1 : (3 / 16 : ℝ) ≤ (n : ℝ) * sSub γ ((2 * n + 1 : ℕ) : ℝ) :=
      hn_wt.trans (mul_le_mul_of_nonneg_left hs_lo (Nat.cast_nonneg _))
    have h2 : (a + 1) * (3 / 16 : ℝ) ≤ (n : ℝ) * ((a + 1) * sSub γ ((2 * n + 1 : ℕ) : ℝ)) := by
      nlinarith
    have hu_nn : 0 ≤ uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-a - 1) :=
      (Real.rpow_pos_of_pos (uSub_pos _ (Nat.cast_nonneg _)) _).le
    have hu_pos1 : 0 ≤ (2 : ℝ) ^ (-a - 1) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) :=
      mul_nonneg (Real.rpow_pos_of_pos (by norm_num) _).le
        (Real.rpow_pos_of_pos (uSub_pos _ (Nat.cast_nonneg _)) _).le
    have hs_pos1 : 0 ≤ (n : ℝ) * ((a + 1) * sSub γ ((2 * n + 1 : ℕ) : ℝ)) :=
      mul_nonneg (Nat.cast_nonneg _) (mul_nonneg hb0.le
        ((by positivity : (0 : ℝ) ≤ 3 / (4 * (((2 * n + 1 : ℕ) : ℝ) + 1))).trans
          (sSub_bounds hγ _ (Nat.cast_nonneg _)).1))
    have h3 : c₁ * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤
        ((n : ℝ) * ((a + 1) * sSub γ ((2 * n + 1 : ℕ) : ℝ))) * uSub γ ((2 * n + 1 : ℕ) : ℝ) ^ (-a - 1) := by
      dsimp only [c₁]
      have hm := mul_le_mul h2 hu_pow_ge hu_pos1 hs_pos1
      linarith
    have h4 := mul_le_mul_of_nonneg_left hwt_lo (Nat.cast_nonneg n)
    linarith
  have hu_le_lin : uSub γ ((n + 1 : ℕ) : ℝ) ≤ (n : ℝ) + 2 := by
    unfold uSub
    have hlogM : M ≤ Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) :=
      log_B_ge (γ := γ) ((n + 1 : ℕ) : ℝ) (Nat.cast_nonneg _)
    have hL1 : 1 ≤ Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M :=
      (one_le_div hM_pos).mpr hlogM
    have hp : (Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M) ^ (-γ) ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos hL1 (by linarith)
    have : ((n + 1 : ℕ) : ℝ) + 1 = (n : ℝ) + 2 := by push_cast; ring
    rw [this]
    nlinarith [show (0 : ℝ) ≤ (n : ℝ) + 2 by positivity]
  have h12δ : 12 * δ ≤ (n : ℝ) * K.weight (a + 1) (2 * n) := by
    have hp1 : ((n : ℝ) + 2) ^ (a + 1) ≤ R ^ (a + 1) :=
      Real.rpow_le_rpow (by positivity) hn2_le hb0.le
    rw [hR_pow, le_div_iff₀ (by positivity)] at hp1
    have hp2 : 12 * δ ≤ c₁ * ((n : ℝ) + 2) ^ (-a - 1) := by
      rw [show (-a - 1 : ℝ) = -(a + 1) by ring, Real.rpow_neg (by positivity),
        le_mul_inv_iff₀ (Real.rpow_pos_of_pos (by positivity) _), mul_comm]
      nlinarith
    have hu_inv : ((n : ℝ) + 2) ^ (-a - 1) ≤ uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) :=
      Real.rpow_le_rpow_of_nonpos (uSub_pos _ (Nat.cast_nonneg _)) hu_le_lin (by linarith)
    linarith [mul_le_mul_of_nonneg_left hu_inv hc₁_pos.le]
  obtain ⟨q, hql, hqr⟩ := K.universal_forced_band_lower hδ_pos.le A safe hn_pos
    (by change 1 + 2 * n ≤ 1 + 2 * n; exact le_rfl : K.k + 2 * n ≤ 1 + 2 * n)
  have hcomb : (n : ℝ) * K.weight (a + 1) (2 * n) / 4 ≤ 2 * (K_st : ℝ) * K.weight a (n + 1) := by
    change (n : ℝ) * K.weight (a + 1) (1 + 2 * n - 1) / 2 - δ ≤ _ at hql
    have hql' : (n : ℝ) * K.weight (a + 1) (2 * n) / 2 - δ ≤ A.read (1 + 2 * n) q - (1 - (K.S a K.k + K.S (a + 1) K.k) / 2) := by
      simpa only [show 1 + 2 * n - 1 = 2 * n by omega] using hql
    have hqr' : A.read (1 + 2 * n) q - (1 - (K.S a K.k + K.S (a + 1) K.k) / 2) ≤ 2 * (K_st : ℝ) * K.weight a (n + 1) + 2 * δ := by
      simpa only [show K.k + n = n + 1 by change 1 + n = n + 1; omega] using hqr
    linarith
  have hwt_hi : K.weight a (n + 1) ≤
      a * (Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M) ^ (-γ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) := by
    have hm := (rpowKernel_mvt_bounds ha0 (uSub γ) (sSub γ)
      (fun t ht => uSub_pos t ht) (fun t ht => uSub_deriv t ht)
      (fun t ht => lt_of_lt_of_le (by positivity) (sSub_bounds hγ t ht).1)
      (fun t₁ t₂ ht₁ hle => sSub_antitone hγ t₁ t₂ ht₁ hle) (n + 1)).2
    have hpush : ((n + 1 : ℕ) : ℝ) + 1 = ((n + 1 + 1 : ℕ) : ℝ) := by push_cast; ring
    rw [hpush] at hm
    have hs_hi := (sSub_bounds hγ ((n + 1 : ℕ) : ℝ) (Nat.cast_nonneg _)).2
    have hprod : uSub γ ((n + 1 : ℕ) : ℝ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) =
        uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a) := by
      conv_lhs => lhs; rw [← Real.rpow_one (uSub γ ((n + 1 : ℕ) : ℝ))]
      rw [← Real.rpow_add (uSub_pos _ (Nat.cast_nonneg _))]
      ring_nf
    have hsimp : sSub γ ((n + 1 : ℕ) : ℝ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a) ≤
        (Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M) ^ (-γ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) := by
      rw [← hprod]
      have hu_nn : 0 ≤ uSub γ ((n + 1 : ℕ) : ℝ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) :=
        mul_nonneg (uSub_pos _ (Nat.cast_nonneg _)).le
          (Real.rpow_pos_of_pos (uSub_pos _ (Nat.cast_nonneg _)) _).le
      have hm1 := mul_le_mul_of_nonneg_right hs_hi hu_nn
      refine hm1.trans_eq ?_
      conv_lhs => rhs; lhs; unfold uSub
      rw [show max 4 (4 * γ) = M by rfl]
      have hne : (((n + 1 : ℕ) : ℝ) + 1) ≠ 0 := by positivity
      field_simp [hne]
    have hm' : K.weight a (n + 1) ≤ a * sSub γ ((n + 1 : ℕ) : ℝ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a) := by
      change uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a) - uSub γ ((n + 1 + 1 : ℕ) : ℝ) ^ (-a) ≤ _
      exact hm
    nlinarith [ha0]
  let L := Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) / M
  have hL_pos : 0 < L := div_pos (hM_pos.trans_le (log_B_ge _ (Nat.cast_nonneg _))) hM_pos
  have hu_pos : 0 < uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) :=
    Real.rpow_pos_of_pos (uSub_pos _ (Nat.cast_nonneg _)) _
  have hc_ineq : c₁ / 4 * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤
      8 * a * (K_st : ℝ) * L ^ (-γ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) := by
    have h1 : c₁ / 4 * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1) ≤ (n : ℝ) * K.weight (a + 1) (2 * n) / 4 := by
      linarith
    have h2 : 2 * (K_st : ℝ) * K.weight a (n + 1) ≤
        2 * (K_st : ℝ) * (a * L ^ (-γ) * uSub γ ((n + 1 : ℕ) : ℝ) ^ (-a - 1)) :=
      mul_le_mul_of_nonneg_left hwt_hi (by positivity)
    linarith
  have hc_cancel : c₁ / 4 ≤ 8 * a * (K_st : ℝ) * L ^ (-γ) := by
    have h := div_le_div_of_nonneg_right hc_ineq hu_pos.le
    rwa [mul_div_cancel_right₀ _ hu_pos.ne', mul_div_cancel_right₀ _ hu_pos.ne'] at h
  have hc_L : (c₁ / (32 * a)) * L ^ γ ≤ (K_st : ℝ) := by
    have hLp : 0 < L ^ γ := Real.rpow_pos_of_pos hL_pos _
    have hm := mul_le_mul_of_nonneg_right hc_cancel hLp.le
    rw [mul_assoc (8 * a * (K_st : ℝ)), ← Real.rpow_add hL_pos, neg_add_cancel, Real.rpow_zero, mul_one] at hm
    have hdiv := div_le_div_of_nonneg_right hm (by positivity : 0 ≤ 8 * a)
    have hsimp_r : 8 * a * (K_st : ℝ) / (8 * a) = (K_st : ℝ) := by
      rw [mul_div_cancel_left₀ _ (by positivity)]
    rw [hsimp_r] at hdiv
    have heq : c₁ / (32 * a) * L ^ γ = c₁ / 4 * L ^ γ / (8 * a) := by ring
    linarith
  have hn1_ge_R2 : R / 2 ≤ Real.exp M + ((n + 1 : ℕ) : ℝ) := by
    have hfloor_lt : R < (N₀ : ℝ) + 1 := Nat.lt_floor_add_one R
    have hn1_ge : R - 2 ≤ ((n + 1 : ℕ) : ℝ) := by
      have hcast : ((n + 1 : ℕ) : ℝ) = (N₀ : ℝ) - 1 := by
        rw [show n + 1 = N₀ - 1 by omega, Nat.cast_sub (by omega : 1 ≤ N₀), Nat.cast_one]
      linarith
    have hR4 : 4 ≤ R := by linarith
    have : R / 2 ≤ R - 2 := by linarith
    linarith [Real.exp_pos M]
  have hcoef_ge : δ ^ (1 / (2 * (a + 1))) ≤ coef := by
    have h := Real.rpow_le_rpow hδ_pos.le hδ_le2 (by positivity : 0 ≤ 1 / (2 * (a + 1)))
    dsimp only [thres2] at h
    rw [← Real.rpow_mul hcoef_pos.le, mul_one_div_cancel (by positivity : 2 * (a + 1) ≠ 0), Real.rpow_one] at h
    exact h
  have hR2_eq : R / 2 = coef * δ ^ (-1 / (a + 1)) := by
    dsimp only [R, coef]
    rw [show c₁ / (12 * δ) = (c₁ / 12) * δ⁻¹ by ring, Real.mul_rpow (by positivity) (by positivity),
      ← Real.rpow_neg_one, ← Real.rpow_mul hδ_pos.le]
    ring_nf
  have hB_ge_pow : δ ^ (-1 / (2 * (a + 1))) ≤ Real.exp M + ((n + 1 : ℕ) : ℝ) := by
    have hmul := mul_le_mul_of_nonneg_right hcoef_ge (Real.rpow_pos_of_pos hδ_pos (-1 / (a + 1))).le
    rw [← Real.rpow_add hδ_pos] at hmul
    have hexp : 1 / (2 * (a + 1)) + (-1 / (a + 1)) = -1 / (2 * (a + 1)) := by field_simp [hb0.ne']; ring
    rw [hexp, ← hR2_eq] at hmul
    exact hmul.trans hn1_ge_R2
  have hlog_ge : (1 / (2 * (a + 1))) * (-Real.log δ) ≤ Real.log (Real.exp M + ((n + 1 : ℕ) : ℝ)) := by
    have h := Real.log_le_log (Real.rpow_pos_of_pos hδ_pos _) hB_ge_pow
    rw [Real.log_rpow hδ_pos] at h
    rw [show (-1 / (2 * (a + 1))) * Real.log δ = (1 / (2 * (a + 1))) * (-Real.log δ) by ring] at h
    exact h
  have hL_ge : (1 / (2 * (a + 1) * M)) * (-Real.log δ) ≤ L := by
    dsimp only [L]
    rw [le_div_iff₀ hM_pos]
    calc (1 / (2 * (a + 1) * M)) * (-Real.log δ) * M
        = (1 / (2 * (a + 1))) * (-Real.log δ) := by field_simp [hM_pos.ne', hb0.ne']
      _ ≤ _ := hlog_ge
  have hneg_log_nn : 0 ≤ -Real.log δ := by
    have := Real.log_neg hδ_pos (by linarith)
    linarith
  have hLγ := Real.rpow_le_rpow (by positivity) hL_ge hγ.le
  rw [Real.mul_rpow (by positivity) hneg_log_nn] at hLγ
  have hfin := mul_le_mul_of_nonneg_left hLγ (by positivity : 0 ≤ c₁ / (32 * a))
  dsimp only [cOut]
  linarith

/-! #### 3b. Critical-line supercritical log-power kernel `logPowerSuper` -/

private noncomputable def uSup (γ t : ℝ) : ℝ :=
  (t + 1) * (Real.log (4 + t) / Real.log 4) ^ γ

private noncomputable def sSup (γ t : ℝ) : ℝ :=
  1 / (t + 1) + γ / ((4 + t) * Real.log (4 + t))

private lemma log4_gt1 : 1 < Real.log 4 := by
  have := Real.exp_one_lt_d9
  rw [← Real.log_exp 1]
  exact Real.log_lt_log (Real.exp_pos 1) (by linarith)

private lemma log4_add_ge (t : ℝ) (ht : 0 ≤ t) : 1 < Real.log (4 + t) :=
  log4_gt1.trans_le (Real.log_le_log (by norm_num) (by linarith))

private lemma uSup_zero (γ : ℝ) : uSup γ 0 = 1 := by
  simp [uSup, Real.log_pos (by norm_num : (1 : ℝ) < 4) |>.ne']

private lemma uSup_ge_lin {γ : ℝ} (hγ : 0 < γ) (t : ℝ) (ht : 0 ≤ t) : t + 1 ≤ uSup γ t := by
  unfold uSup
  have h1 : 1 ≤ Real.log (4 + t) / Real.log 4 :=
    (one_le_div (by linarith [log4_gt1])).mpr (Real.log_le_log (by norm_num) (by linarith))
  have hp : 1 ≤ (Real.log (4 + t) / Real.log 4) ^ γ := Real.one_le_rpow h1 hγ.le
  nlinarith [show (0 : ℝ) ≤ t + 1 by linarith]

private lemma uSup_pos {γ : ℝ} (hγ : 0 < γ) (t : ℝ) (ht : 0 ≤ t) : 0 < uSup γ t :=
  lt_of_lt_of_le (by linarith) (uSup_ge_lin hγ t ht)

private lemma sSup_pos {γ : ℝ} (hγ : 0 < γ) (t : ℝ) (ht : 0 ≤ t) : 0 < sSup γ t := by
  unfold sSup
  have h1 : 0 < 1 / (t + 1) := by positivity
  have h2 : 0 ≤ γ / ((4 + t) * Real.log (4 + t)) :=
    div_nonneg hγ.le (mul_nonneg (by linarith) (by linarith [log4_add_ge t ht]))
  linarith

private lemma sSup_antitone {γ : ℝ} (hγ : 0 < γ) (t₁ t₂ : ℝ) (ht₁ : 0 ≤ t₁) (hle : t₁ ≤ t₂) :
    sSup γ t₂ ≤ sSup γ t₁ := by
  unfold sSup
  have h1 : 1 / (t₂ + 1) ≤ 1 / (t₁ + 1) :=
    one_div_le_one_div_of_le (by linarith) (by linarith)
  have hden : (4 + t₁) * Real.log (4 + t₁) ≤ (4 + t₂) * Real.log (4 + t₂) :=
    mul_le_mul (by linarith) (Real.log_le_log (by linarith) (by linarith))
      (by linarith [log4_add_ge t₁ ht₁]) (by linarith)
  have h2 : γ / ((4 + t₂) * Real.log (4 + t₂)) ≤ γ / ((4 + t₁) * Real.log (4 + t₁)) :=
    div_le_div_of_nonneg_left hγ.le (mul_pos (by linarith) (by linarith [log4_add_ge t₁ ht₁])) hden
  linarith

private lemma uSup_deriv {γ : ℝ} (t : ℝ) (ht : 0 ≤ t) :
    HasDerivAt (uSup γ) (uSup γ t * sSup γ t) t := by
  have h4t : 0 < 4 + t := by linarith
  have hl4 : 0 < Real.log 4 := by linarith [log4_gt1]
  have hl4t : 0 < Real.log (4 + t) := by linarith [log4_add_ge t ht]
  have hL : 0 < Real.log (4 + t) / Real.log 4 := div_pos hl4t hl4
  have d1 : HasDerivAt (fun x : ℝ => x + 1) 1 t := (hasDerivAt_id t).add_const 1
  have dlog : HasDerivAt (fun x : ℝ => Real.log (4 + x) / Real.log 4) ((1 / (4 + t)) / Real.log 4) t := by
    have hadd : HasDerivAt (fun x : ℝ => 4 + x) 1 t := (hasDerivAt_id t).const_add 4
    simpa [div_eq_mul_inv] using (hadd.log h4t.ne').div_const (Real.log 4)
  have dp : HasDerivAt (fun x : ℝ => (Real.log (4 + x) / Real.log 4) ^ γ)
      (γ * (Real.log (4 + t) / Real.log 4) ^ (γ - 1) * ((1 / (4 + t)) / Real.log 4)) t := by
    have h := dlog.rpow_const (p := γ) (Or.inl hL.ne')
    convert h using 1; ring
  refine (d1.mul dp).congr_deriv ?_
  have hrl : (Real.log (4 + t) / Real.log 4) ^ (γ - 1) =
      (Real.log (4 + t) / Real.log 4) ^ γ / (Real.log (4 + t) / Real.log 4) := by
    rw [Real.rpow_sub hL, Real.rpow_one]
  change 1 * (Real.log (4 + t) / Real.log 4) ^ γ +
      (t + 1) * (γ * (Real.log (4 + t) / Real.log 4) ^ (γ - 1) * (1 / (4 + t) / Real.log 4)) =
    uSup γ t * sSup γ t
  unfold uSup sSup
  rw [hrl]
  field_simp [show t + 1 ≠ 0 by positivity, h4t.ne', hl4t.ne', hl4.ne']

noncomputable def logPowerSuper {γ a : ℝ} (hγ : 0 < γ) (ha : 2 ≤ a) : KernelFamily a (a + 1) :=
  mkRpowKernel (by linarith) (by linarith) (uSup γ) (sSup γ)
    (uSup_zero γ)
    (fun t ht => uSup_pos hγ t ht)
    (fun t ht => uSup_deriv t ht)
    (fun t ht => sSup_pos hγ t ht)
    (fun t₁ t₂ ht₁ hle => sSup_antitone hγ t₁ t₂ ht₁ hle)
    (tendsto_atTop_mono' atTop (eventually_ge_atTop 0 |>.mono fun t ht => uSup_ge_lin hγ t ht)
      (tendsto_atTop_add_const_right _ 1 tendsto_id))
    (by
      have hu1 : (2 : ℝ) ≤ uSup γ 1 := by linarith [uSup_ge_lin hγ 1 (by norm_num)]
      have hp2 : (4 : ℝ) ≤ uSup γ 1 ^ (2 : ℝ) := by
        have h := Real.rpow_le_rpow (by norm_num) hu1 (by norm_num : (0 : ℝ) ≤ 2)
        have h24 : (2 : ℝ) ^ (2 : ℝ) = 4 := by norm_num
        linarith
      have hpa : uSup γ 1 ^ (2 : ℝ) ≤ uSup γ 1 ^ a :=
        Real.rpow_le_rpow_of_exponent_le (by linarith) ha
      linarith [Real.exp_one_lt_d9])

/-- Critical-line supercritical clocked upper bound: for `logPowerSuper γ a` (`γ > 0`, `2 ≤ a`),
for small `δ`, there exists a clocked predictor of size `O(ln (1/δ))`. -/
theorem logPowerSuper_log_upper {γ a : ℝ} (hγ : 0 < γ) (ha : 2 ≤ a) :
    let K := logPowerSuper hγ ha
    ∃ (C δ₀ : ℝ), 0 < C ∧ 0 < δ₀ ∧
      ∀ δ ∈ Ioo (0 : ℝ) δ₀,
        ∃ (K_st : ℕ) (A : Clocked (Fin K_st) Bool ℝ),
          (K_st : ℝ) ≤ C * (-Real.log δ) ∧
          ∀ w, K.Accurate δ w (output A id w) := by
  intro K
  have ha0 : 0 < a := by linarith
  have hb0 : 0 < a + 1 := by linarith
  have hgain (j : ℕ) (hj : 1 ≤ j) : (5 / 4 : ℝ) * K.weight (a + 1) j ≤ K.weight a j := by
    let φ : ℝ → ℝ := fun t => uSup γ t ^ (-a) - (5 / 4 : ℝ) * uSup γ t ^ (-(a + 1))
    let dφ : ℝ → ℝ := fun t => -sSup γ t * uSup γ t ^ (-a) * (a - (5 / 4 : ℝ) * (a + 1) * (uSup γ t)⁻¹)
    have hderiv (t : ℝ) (ht : 0 ≤ t) : HasDerivAt φ (dφ t) t := by
      have hu_pos := uSup_pos hγ t ht
      have d1 : HasDerivAt (fun x => uSup γ x ^ (-a)) ((-a) * uSup γ t ^ (-a - 1) * (uSup γ t * sSup γ t)) t := by
        have h := (uSup_deriv t ht).rpow_const (p := -a) (Or.inl hu_pos.ne')
        convert h using 1; ring
      have d2 : HasDerivAt (fun x => (5 / 4 : ℝ) * uSup γ x ^ (-(a + 1)))
          ((5 / 4 : ℝ) * (-(a + 1) * uSup γ t ^ (-(a + 1) - 1) * (uSup γ t * sSup γ t))) t := by
        have h := ((uSup_deriv t ht).rpow_const (p := -(a + 1)) (Or.inl hu_pos.ne')).const_mul (5 / 4 : ℝ)
        convert h using 1; ring
      refine (d1.sub d2).congr_deriv ?_
      dsimp only [dφ]
      have ha1 : uSup γ t ^ (-a - 1) * uSup γ t = uSup γ t ^ (-a) := by
        conv_lhs => rhs; rw [← Real.rpow_one (uSup γ t)]
        rw [← Real.rpow_add hu_pos]; ring_nf
      have ha2 : uSup γ t ^ (-(a + 1) - 1) * uSup γ t = uSup γ t ^ (-a) * (uSup γ t)⁻¹ := by
        conv_lhs => rhs; rw [← Real.rpow_one (uSup γ t)]
        rw [← Real.rpow_add hu_pos, ← Real.rpow_neg_one, ← Real.rpow_add hu_pos]; ring_nf
      calc (-a) * uSup γ t ^ (-a - 1) * (uSup γ t * sSup γ t) -
            (5 / 4 : ℝ) * (-(a + 1) * uSup γ t ^ (-(a + 1) - 1) * (uSup γ t * sSup γ t))
          = -a * sSup γ t * (uSup γ t ^ (-a - 1) * uSup γ t) +
            (5 / 4 : ℝ) * (a + 1) * sSup γ t * (uSup γ t ^ (-(a + 1) - 1) * uSup γ t) := by ring
        _ = -sSup γ t * uSup γ t ^ (-a) * (a - (5 / 4 : ℝ) * (a + 1) * (uSup γ t)⁻¹) := by
            rw [ha1, ha2]; ring
    obtain ⟨ξ, hξ, heq⟩ := exists_hasDerivAt_eq_slope φ dφ (by linarith : (j : ℝ) < (j : ℝ) + 1)
      (fun t ht => (hderiv t ((Nat.cast_nonneg j).trans ht.1)).continuousAt.continuousWithinAt)
      (fun t ht => hderiv t ((Nat.cast_nonneg j).trans ht.1.le))
    have hξ_ge1 : 1 ≤ ξ := (by exact_mod_cast hj : (1 : ℝ) ≤ j).trans hξ.1.le
    have huξ : 2 ≤ uSup γ ξ := by linarith [uSup_ge_lin hγ ξ (by linarith)]
    have hinv : (uSup γ ξ)⁻¹ ≤ 1 / 2 := inv_le_of_inv_le₀ (by norm_num) (by linarith)
    have hbrac : 0 ≤ a - (5 / 4 : ℝ) * (a + 1) * (uSup γ ξ)⁻¹ := by
      have hm : (5 / 4 : ℝ) * (a + 1) * (uSup γ ξ)⁻¹ ≤ (5 / 4 : ℝ) * (a + 1) * (1 / 2) :=
        mul_le_mul_of_nonneg_left hinv (by positivity)
      linarith
    have hdφ_le : dφ ξ ≤ 0 := by
      dsimp only [dφ]
      have hp1 : 0 ≤ sSup γ ξ * uSup γ ξ ^ (-a) :=
        mul_nonneg (sSup_pos hγ ξ (by linarith)).le (Real.rpow_pos_of_pos (uSup_pos hγ ξ (by linarith)) _).le
      nlinarith
    have hdiff1 : ((j : ℝ) + 1) - (j : ℝ) = 1 := by ring
    rw [hdiff1, div_one] at heq
    have hle : φ ((j : ℝ) + 1) ≤ φ (j : ℝ) := by linarith
    dsimp only [φ] at hle
    change (5 / 4 : ℝ) * (K.S (a + 1) j - K.S (a + 1) (j + 1)) ≤ K.S a j - K.S a (j + 1)
    have hpush : ((j + 1 : ℕ) : ℝ) = (j : ℝ) + 1 := by push_cast; ring
    change (5 / 4 : ℝ) * (uSup γ (j : ℝ) ^ (-(a + 1)) - uSup γ ((j + 1 : ℕ) : ℝ) ^ (-(a + 1))) ≤
      uSup γ (j : ℝ) ^ (-a) - uSup γ ((j + 1 : ℕ) : ℝ) ^ (-a)
    rw [hpush]
    linarith
  have hWbpos (j : ℕ) (hj : 1 ≤ j) : 0 < K.weight (a + 1) j := by
    have hm := (rpowKernel_mvt_bounds hb0 (uSup γ) (sSup γ)
      (fun t ht => uSup_pos hγ t ht) (fun t ht => uSup_deriv t ht)
      (fun t ht => sSup_pos hγ t ht) (fun t₁ t₂ ht₁ hle => sSup_antitone hγ t₁ t₂ ht₁ hle) j).1
    have hp : 0 < (a + 1) * sSup γ ((j : ℝ) + 1) * uSup γ ((j : ℝ) + 1) ^ (-(a + 1)) :=
      mul_pos (mul_pos hb0 (sSup_pos hγ _ (by positivity)))
        (Real.rpow_pos_of_pos (uSup_pos hγ _ (by positivity)) _)
    change 0 < uSup γ (j : ℝ) ^ (-(a + 1)) - uSup γ ((j + 1 : ℕ) : ℝ) ^ (-(a + 1))
    have hpush : ((j + 1 : ℕ) : ℝ) = (j : ℝ) + 1 := by push_cast; ring
    rw [hpush]
    exact hp.trans_le hm
  let cSup : ℝ := a * (3 : ℝ) ^ (-a - 1) * (2 : ℝ) ^ (-a * γ)
  have hcSup : 0 < cSup := by positivity
  let thresh : ℝ := 4 ^ ((1 / cSup) ^ (1 / γ))
  let J₀ : ℕ := Nat.ceil thresh + 1
  have hpay (p : ℕ) (hp : J₀ ≤ p) :
      K.S (a + 1) (p + 1) ≤ K.weight a (1 + ⌊(2 : ℝ) * ((p : ℝ) + 1)⌋₊) := by
    have hfl_eq : ⌊(2 : ℝ) * ((p : ℝ) + 1)⌋₊ = 2 * p + 2 := by
      have : (2 : ℝ) * ((p : ℝ) + 1) = ((2 * p + 2 : ℕ) : ℝ) := by push_cast; ring
      rw [this, Nat.floor_natCast]
    rw [hfl_eq]
    let d := 1 + (2 * p + 2)
    have hm := (rpowKernel_mvt_bounds ha0 (uSup γ) (sSup γ)
      (fun t ht => uSup_pos hγ t ht) (fun t ht => uSup_deriv t ht)
      (fun t ht => sSup_pos hγ t ht) (fun t₁ t₂ ht₁ hle => sSup_antitone hγ t₁ t₂ ht₁ hle) d).1
    have hd_val : ((d : ℝ) + 1) = 2 * (p : ℝ) + 4 := by dsimp [d]; push_cast; ring
    have hs_ge : 1 / (2 * (p : ℝ) + 5) ≤ sSup γ (2 * (p : ℝ) + 4) := by
      unfold sSup
      have hnonneg : 0 ≤ γ / ((4 + (2 * (p : ℝ) + 4)) * Real.log (4 + (2 * (p : ℝ) + 4))) := by
        have := log4_add_ge (2 * (p : ℝ) + 4) (by positivity)
        positivity
      rw [show (2 * (p : ℝ) + 4) + 1 = 2 * (p : ℝ) + 5 by ring]
      linarith
    have hp1_ge1 : (1 : ℝ) ≤ p := by
      have ht : 1 ≤ thresh := Real.one_le_rpow (by norm_num) (by positivity)
      have hc : 1 ≤ Nat.ceil thresh := Nat.one_le_cast.mp (by exact_mod_cast (ht.trans (Nat.le_ceil _)))
      exact_mod_cast (hc.trans (Nat.le_trans (Nat.le_succ _) (by omega)))
    have hL_ratio : Real.log (4 + (2 * (p : ℝ) + 4)) / Real.log 4 ≤
        2 * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) := by
      have hquad : 4 + (2 * (p : ℝ) + 4) ≤ (4 + ((p : ℝ) + 1)) ^ 2 := by nlinarith [hp1_ge1]
      have hlog := Real.log_le_log (by positivity) hquad
      rw [Real.log_pow] at hlog
      have hl4 := log4_gt1
      rw [mul_div_assoc', div_le_div_iff_of_pos_right (by linarith)]
      simpa using hlog
    have hL_pos : 0 < Real.log (4 + ((p : ℝ) + 1)) / Real.log 4 :=
      div_pos (by linarith [log4_add_ge ((p : ℝ) + 1) (by positivity)]) (by linarith [log4_gt1])
    have hL2_pos : 0 < Real.log (4 + (2 * (p : ℝ) + 4)) / Real.log 4 :=
      div_pos (by linarith [log4_add_ge (2 * (p : ℝ) + 4) (by positivity)]) (by linarith [log4_gt1])
    have hu_rpow : (Real.log (4 + (2 * (p : ℝ) + 4)) / Real.log 4) ^ (-a * γ) ≥
        (2 : ℝ) ^ (-a * γ) * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-a * γ) := by
      have hnonpos : -a * γ ≤ 0 := by nlinarith [ha0, hγ]
      have h := Real.rpow_le_rpow_of_nonpos hL2_pos hL_ratio hnonpos
      rwa [Real.mul_rpow (by norm_num) hL_pos.le] at h
    have hlin_rpow : (2 * (p : ℝ) + 5) ^ (-a - 1) ≥ (3 : ℝ) ^ (-a - 1) * ((p : ℝ) + 2) ^ (-a - 1) := by
      have h3 : 2 * (p : ℝ) + 5 ≤ 3 * ((p : ℝ) + 2) := by linarith
      have h : (3 * ((p : ℝ) + 2)) ^ (-a - 1) ≤ (2 * (p : ℝ) + 5) ^ (-a - 1) :=
        Real.rpow_le_rpow_of_nonpos (by positivity) h3 (by linarith)
      rwa [Real.mul_rpow (by positivity : 0 ≤ (3 : ℝ)) (by positivity : 0 ≤ (p : ℝ) + 2)] at h
    have hw_prod : sSup γ (2 * (p : ℝ) + 4) * uSup γ (2 * (p : ℝ) + 4) ^ (-a) ≥
        (2 * (p : ℝ) + 5) ^ (-a - 1) * (Real.log (4 + (2 * (p : ℝ) + 4)) / Real.log 4) ^ (-a * γ) := by
      have hu_p : 0 < uSup γ (2 * (p : ℝ) + 4) := uSup_pos hγ _ (by positivity)
      have hm1 := mul_le_mul_of_nonneg_right hs_ge (Real.rpow_pos_of_pos hu_p (-a)).le
      unfold uSup at hm1 ⊢
      have h25 : (2 * (p : ℝ) + 4) + 1 = 2 * (p : ℝ) + 5 := by ring
      rw [h25] at hm1 ⊢
      rw [Real.mul_rpow (by positivity) (Real.rpow_nonneg hL2_pos.le _), ← Real.rpow_mul hL2_pos.le] at hm1 ⊢
      have hpow_neg1 : (1 / (2 * (p : ℝ) + 5)) * (2 * (p : ℝ) + 5) ^ (-a) = (2 * (p : ℝ) + 5) ^ (-a - 1) := by
        rw [one_div, ← Real.rpow_neg_one, ← Real.rpow_add (by positivity)]; ring_nf
      calc (2 * (p : ℝ) + 5) ^ (-a - 1) * (Real.log (4 + (2 * (p : ℝ) + 4)) / Real.log 4) ^ (-a * γ)
          = (1 / (2 * (p : ℝ) + 5)) * ((2 * (p : ℝ) + 5) ^ (-a) *
              (Real.log (4 + (2 * (p : ℝ) + 4)) / Real.log 4) ^ (γ * -a)) := by
            rw [← hpow_neg1, ← mul_assoc]; congr 2; rw [mul_comm]
        _ ≤ _ := hm1
    have hc_prod : a * sSup γ (2 * (p : ℝ) + 4) * uSup γ (2 * (p : ℝ) + 4) ^ (-a) ≥
        cSup * ((p : ℝ) + 2) ^ (-a - 1) * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-a * γ) := by
      have hm := mul_le_mul hlin_rpow hu_rpow (by positivity) (by positivity)
      have hm2 := mul_le_mul_of_nonneg_left (hm.trans hw_prod) ha0.le
      dsimp only [cSup]
      nlinarith
    have hL_ge : 1 ≤ cSup * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ γ := by
      have hp_t : thresh ≤ 4 + ((p : ℝ) + 1) := by
        have : (Nat.ceil thresh : ℝ) ≤ p := by exact_mod_cast (Nat.le_trans (Nat.le_succ _) hp)
        exact (Nat.le_ceil thresh).trans (this.trans (by linarith))
      have hl : (1 / cSup) ^ (1 / γ) ≤ Real.log (4 + ((p : ℝ) + 1)) / Real.log 4 := by
        have hlog := Real.log_le_log (Real.rpow_pos_of_pos (by norm_num) _) hp_t
        have hlog_eq : Real.log thresh = ((1 / cSup) ^ (1 / γ)) * Real.log 4 := by
          rw [show thresh = (4 : ℝ) ^ ((1 / cSup) ^ (1 / γ)) by rfl, Real.log_rpow (by norm_num)]
        rw [hlog_eq] at hlog
        exact (le_div_iff₀ (by linarith [log4_gt1])).mpr hlog
      have hpγ := Real.rpow_le_rpow (by positivity) hl hγ.le
      rw [← Real.rpow_mul (by positivity), one_div_mul_cancel hγ.ne', Real.rpow_one] at hpγ
      rw [mul_comm]
      exact (div_le_iff₀ hcSup).mp hpγ
    have hS_eq : K.S (a + 1) (p + 1) =
        ((p : ℝ) + 2) ^ (-a - 1) * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-(a + 1) * γ) := by
      change uSup γ ((p + 1 : ℕ) : ℝ) ^ (-(a + 1)) = _
      unfold uSup
      have hpush1 : ((p + 1 : ℕ) : ℝ) = (p : ℝ) + 1 := by push_cast; ring
      have hpush2 : ((p : ℝ) + 1) + 1 = (p : ℝ) + 2 := by ring
      rw [hpush1, hpush2, Real.mul_rpow (by positivity) (Real.rpow_nonneg hL_pos.le _),
        ← Real.rpow_mul hL_pos.le]
      ring_nf
    have hcomb_tail : K.S (a + 1) (p + 1) ≤
        cSup * ((p : ℝ) + 2) ^ (-a - 1) * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-a * γ) := by
      have hm := mul_le_mul_of_nonneg_left hL_ge (by positivity : 0 ≤ ((p : ℝ) + 2) ^ (-a - 1) *
        (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-(a + 1) * γ))
      have heq_rpow : (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-(a + 1) * γ) *
          (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ γ =
          (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-a * γ) := by
        rw [← Real.rpow_add hL_pos]; ring_nf
      calc K.S (a + 1) (p + 1)
          ≤ ((p : ℝ) + 2) ^ (-a - 1) * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-(a + 1) * γ) *
              (cSup * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ γ) := by
            rw [hS_eq]; simpa [mul_one] using hm
        _ = cSup * ((p : ℝ) + 2) ^ (-a - 1) * (Real.log (4 + ((p : ℝ) + 1)) / Real.log 4) ^ (-a * γ) := by
            rw [mul_assoc _ _ (cSup * _), mul_left_comm _ cSup, heq_rpow]; ring
    have hwt_eval : a * sSup γ (2 * (p : ℝ) + 4) * uSup γ (2 * (p : ℝ) + 4) ^ (-a) ≤ K.weight a d := by
      rw [← hd_val]
      change _ ≤ uSup γ (d : ℝ) ^ (-a) - uSup γ ((d + 1 : ℕ) : ℝ) ^ (-a)
      have hpush : ((d + 1 : ℕ) : ℝ) = (d : ℝ) + 1 := by push_cast; ring
      rw [hpush]
      exact hm
    exact hcomb_tail.trans (hc_prod.trans hwt_eval)
  obtain ⟨C, hC_pos, hsup⟩ := K.supercritical_geometric_upper rfl (by norm_num) hgain hWbpos
    (by norm_num : (1 : ℝ) < 2) J₀ hpay
  let δ₀ : ℝ := 1 / 4
  let C_out : ℝ := C * ((2 / (a + 1)) + Real.log 3 + 1)
  refine ⟨C_out, δ₀, by positivity, by norm_num, fun δ hδ => ?_⟩
  have hδpos : 0 < δ := hδ.1
  have hδlt : δ < 1 / 4 := hδ.2
  have hlog2_lt : Real.log 2 < 1 := by
    have h2 : (2 : ℝ) < Real.exp 1 := by linarith [Real.add_one_lt_exp (one_ne_zero : (1 : ℝ) ≠ 0)]
    linarith [Real.log_lt_log (by norm_num) h2, Real.log_exp 1]
  have hneg_log_gt1 : 1 < -Real.log δ := by
    have h1 := Real.log_lt_log hδpos (by linarith : δ < 1 / 4)
    have hlog4 : Real.log (1 / 4 : ℝ) = -(2 * Real.log 2) := by
      rw [one_div, Real.log_inv, show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; ring
    have hgt : 1 < 2 * Real.log 2 := by
      have : (2 : ℝ) ^ 2 = 4 := by norm_num
      linarith [log4_gt1, show Real.log 4 = 2 * Real.log 2 by rw [← this, Real.log_pow]; ring]
    linarith
  let H := Nat.ceil (δ ^ (-1 / (a + 1)))
  have hHb : K.S (a + 1) H ≤ δ := by
    have hH_ge : δ ^ (-1 / (a + 1)) ≤ (H : ℝ) := Nat.le_ceil _
    have hH_lin : (H : ℝ) ≤ uSup γ (H : ℝ) := by linarith [uSup_ge_lin hγ (H : ℝ) (Nat.cast_nonneg _)]
    have h1 : uSup γ (H : ℝ) ^ (-(a + 1)) ≤ (H : ℝ) ^ (-(a + 1)) :=
      Real.rpow_le_rpow_of_nonpos (by positivity) hH_lin (by linarith)
    have h2 : (H : ℝ) ^ (-(a + 1)) ≤ (δ ^ (-1 / (a + 1))) ^ (-(a + 1)) :=
      Real.rpow_le_rpow_of_nonpos (Real.rpow_pos_of_pos hδpos _) hH_ge (by linarith)
    rw [← Real.rpow_mul hδpos.le] at h2
    have hexp : (-1 / (a + 1)) * (-(a + 1)) = 1 := by field_simp [hb0.ne']
    rw [hexp, Real.rpow_one] at h2
    exact h1.trans h2
  obtain ⟨K_st, A, hKbud, hAsafe⟩ := hsup H δ hHb
  refine ⟨K_st, A, ?_, hAsafe⟩
  have hH_lt : (H : ℝ) < δ ^ (-1 / (a + 1)) + 1 := Nat.ceil_lt_add_one (by positivity)
  have hpow_ge1 : 1 ≤ δ ^ (-1 / (a + 1)) :=
    Real.one_le_rpow_of_pos_of_le_one_of_nonpos hδpos (by linarith) (div_nonpos_of_nonpos_of_nonneg (by norm_num) hb0.le)
  have hH1 : (H : ℝ) + 1 ≤ 3 * δ ^ (-1 / (a + 1)) := by linarith
  have hlogH : Real.log ((H : ℝ) + 1) ≤ Real.log 3 + (1 / (a + 1)) * (-Real.log δ) := by
    have h1 := Real.log_le_log (by positivity) hH1
    rw [Real.log_mul (by norm_num) (by positivity), Real.log_rpow hδpos] at h1
    rw [show (-1 / (a + 1)) * Real.log δ = (1 / (a + 1)) * (-Real.log δ) by ring] at h1
    exact h1
  have hbound : Real.log ((H : ℝ) + 1) + 1 ≤
      ((2 / (a + 1)) + Real.log 3 + 1) * (-Real.log δ) := by
    have hlog3_nn : 0 ≤ Real.log 3 := Real.log_nonneg (by norm_num)
    have h21 : 1 / (a + 1) ≤ 2 / (a + 1) := div_le_div_of_nonneg_right (by norm_num) hb0.le
    have hlin1 : Real.log 3 + 1 ≤ (Real.log 3 + 1) * (-Real.log δ) :=
      le_mul_of_one_le_right (by linarith) hneg_log_gt1.le
    have hlin2 : (1 / (a + 1)) * (-Real.log δ) ≤ (2 / (a + 1)) * (-Real.log δ) :=
      mul_le_mul_of_nonneg_right h21 (by linarith)
    rw [add_mul, add_mul]
    linarith [hlogH, hlin1, hlin2]
  have hKbud' : (K_st : ℝ) ≤ C * (((2 / (a + 1)) + Real.log 3 + 1) * (-Real.log δ)) :=
    hKbud.trans (mul_le_mul_of_nonneg_left (by simpa using hbound) hC_pos.le)
  dsimp only [C_out]
  linarith

end CriticalLine

end
end GeneralKernel

