import CausalCore
import Terminal
import RCMinimax
import RCFull
import PowerLawFilter
import BoundedRealInput
import RandomizedLower
import GeneralKernel
import Mathlib

/-!
# Extremal-history geometry for real-input causal filters

Unifies deterministic and randomized finite-state lower bounds on continuous bounded
streams `u_t ∈ [0, 1]` through extremal affine rays along the feasibility boundary:
1. `FilterPair` & `ExtremalRay`: linear shift-invariant filter pairs over `[0, 1]^*`
   paired with unit-parameter extremal rays `γ : [0, 1] → List ℝ`.
2. Neutral-face lower bounds (`neutral_face_linear_lower`, `neutral_face_randomized_lower`):
   when `s1 = s0 > 0`, uniform grids force `Ω(s0 / δ)` states (and `(1 - η) * s0 / (2 * δ)`
   for randomized offline compressors).
3. Strict-vertex lower bounds (`strict_vertex_log_lower`, `strict_vertex_randomized_lower`):
   when `0 < s0 < s1`, exponential slack spacing forces
   `Ω(log(1 + (s1 - s0)/(2δ)) / log(s1 / s0))` states.
4. `slope_ratio_limit_unification`: as `ρ = s1 / s0 ↓ 1`, the logarithmic vertex bound
   converges continuously to the neutral-face `Ω(s0 / δ)` barrier.
5. Concrete instantiations for RC exponential filters (recovering and randomizing both
   logarithmic vertices and tied-peak `Ω(1/δ)` faces), general monotone single-crossing
   `KernelFamily` instances, and power-law `[a, b]` (`2 ≤ a < b`) real-input barriers
   (`powerlaw_real_offline_log_lower`, `powerlaw_real_randomized_lower`).
-/

namespace ExtremalGeometry
noncomputable section
open Classical Set Filter Topology

/-- Two nonnegative linear impulse-response kernels on `[0, 1]^*` with global worst-case
endpoint spread bounded by `D`. -/
structure FilterPair where
  w0 : ℕ → ℝ
  w1 : ℕ → ℝ
  w0_nonneg : ∀ j, 0 ≤ w0 j
  w1_nonneg : ∀ j, 0 ≤ w1 j
  D : ℝ
  D_nonneg : 0 ≤ D
  diam_le : ∀ w, BoundedReal.UnitStream w →
    |(∑ j ∈ Finset.range w.length, w1 j * BoundedReal.recentReal w j) -
      (∑ j ∈ Finset.range w.length, w0 j * BoundedReal.recentReal w j)| ≤ D

namespace FilterPair

def eval0 (F : FilterPair) (w : List ℝ) : ℝ :=
  ∑ j ∈ Finset.range w.length, F.w0 j * BoundedReal.recentReal w j

def eval1 (F : FilterPair) (w : List ℝ) : ℝ :=
  ∑ j ∈ Finset.range w.length, F.w1 j * BoundedReal.recentReal w j

def Safe (F : FilterPair) (δ : ℝ) (w : List ℝ) (y : ℝ) : Prop :=
  |F.eval0 w - y| ≤ F.D / 2 + δ ∧ |F.eval1 w - y| ≤ F.D / 2 + δ

def TimedOffline (F : FilterPair) (δ : ℝ) (K : ℕ) : Prop :=
  ∃ (enc : List ℝ → Fin K) (dec : ℕ → Fin K → ℝ),
    ∀ w, BoundedReal.UnitStream w → F.Safe δ w (dec w.length (enc w))

/-- An affine 1-parameter family of `[0, 1]` streams of fixed length `L` starting (`t = 0`)
at an extremal separation `c1 - c0 = F.D` with linear slopes `0 < s0 ≤ s1`. -/
structure ExtremalRay (F : FilterPair) where
  L : ℕ
  γ : ℝ → List ℝ
  c0 : ℝ
  c1 : ℝ
  s0 : ℝ
  s1 : ℝ
  unit : ∀ t ∈ Icc (0 : ℝ) 1, BoundedReal.UnitStream (γ t)
  len : ∀ t ∈ Icc (0 : ℝ) 1, (γ t).length = L
  eval0_eq : ∀ t ∈ Icc (0 : ℝ) 1, F.eval0 (γ t) = c0 - s0 * t
  eval1_eq : ∀ t ∈ Icc (0 : ℝ) 1, F.eval1 (γ t) = c1 - s1 * t
  extremal : c1 - c0 = F.D
  s0_pos : 0 < s0
  s0_le_s1 : s0 ≤ s1

end FilterPair

open FilterPair

private lemma offlineFailProb_mono_ok {K : ℕ} {R U Y : Type} [Fintype R]
    (E : RandomizedLower.RandOffline K R U Y) {ok₁ ok₂ : List U → Y → Prop}
    (himp : ∀ w y, ok₂ w y → ok₁ w y) (w : List U) :
    RandomizedLower.offlineFailProb E ok₁ w ≤ RandomizedLower.offlineFailProb E ok₂ w := by
  unfold RandomizedLower.offlineFailProb
  refine Finset.sum_le_sum fun s _ => ?_
  refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun r _ => ?_) (E.enc_nonneg w s)
  by_cases h₂ : ok₂ w (E.dec s r)
  · have h₁ : ok₁ w (E.dec s r) := himp w _ h₂
    simp [h₁, h₂]
  · simp only [h₂, ite_false]
    split_ifs
    · exact E.coin_nonneg r
    · exact le_rfl

private lemma safe_disjoint_of_gap {F : FilterPair} {δ : ℝ} {w₁ w₂ : List ℝ}
    (hgap : F.D + 2 * δ < F.eval1 w₂ - F.eval0 w₁) :
    ∀ y, ¬ (F.Safe δ w₁ y ∧ F.Safe δ w₂ y) := by
  intro y ⟨h1, h2⟩
  have hlo : F.eval1 w₂ - y ≤ F.D / 2 + δ := (abs_le.mp h2.2).2
  have hhi : y - F.eval0 w₁ ≤ F.D / 2 + δ := by linarith [(abs_le.mp h1.1).1]
  linarith

private lemma timedOffline_to_randOffline {F : FilterPair} {δ : ℝ} {K L : ℕ}
    (hdet : F.TimedOffline δ K) :
    ∃ E : RandomizedLower.RandOffline K Unit ℝ ℝ,
      RandomizedLower.RandOfflineSafe E
        (fun w y => BoundedReal.UnitStream w → w.length = L → F.Safe δ w y) 0 := by
  obtain ⟨enc_det, dec_det, hsafe⟩ := hdet
  refine ⟨{
    enc := fun w s => if enc_det w = s then 1 else 0
    enc_nonneg := fun w s => by split_ifs <;> norm_num
    enc_sum := fun w => by simp
    coin := fun _ => 1
    coin_nonneg := fun _ => zero_le_one
    coin_sum := by simp
    dec := fun s _ => dec_det L s
  }, fun w => ?_⟩
  unfold RandomizedLower.offlineFailProb
  by_cases hcond : BoundedReal.UnitStream w ∧ w.length = L
  · have hok : F.Safe δ w (dec_det L (enc_det w)) := hcond.2 ▸ hsafe w hcond.1
    simp only [Finset.univ_unique, Finset.sum_singleton]
    rw [Finset.sum_eq_single (enc_det w)]
    · simp only [ite_true, one_mul]
      split_ifs with hp
      · exact le_rfl
      · exact False.elim (hp (fun _ _ => hok))
    · intro s _ hs
      have hne : enc_det w ≠ s := hs.symm
      simp [hne]
    · intro hmem
      exact False.elim (hmem (Finset.mem_univ _))
  · have hp (s : Fin K) : BoundedReal.UnitStream w → w.length = L → F.Safe δ w (dec_det L s) :=
      fun hw hl => False.elim (hcond ⟨hw, hl⟩)
    dsimp only [RandomizedLower.offlineFailProb]
    refine (Finset.sum_eq_zero fun s _ => ?_).le
    simp only [Finset.univ_unique, Finset.sum_singleton]
    split_ifs with _ h2
    · exact mul_zero _
    · exact False.elim (h2 (hp s))
    · exact zero_mul _
    · exact zero_mul _

private lemma ray_ceil_rand_lower {F : FilterPair} (R : ExtremalRay F)
    {δ η X : ℝ} (hη : η ≤ 1) (hX : 0 < X)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = R.L → F.Safe δ w y) η)
    (hgrid : ∀ {m : ℕ}, 2 ≤ m → ((m - 1 : ℕ) : ℝ) < X →
      ∃ (t : Fin m → ℝ), (∀ i, t i ∈ Icc (0 : ℝ) 1) ∧
        ∀ i j : Fin m, i.val < j.val →
          F.D + 2 * δ < F.eval1 (R.γ (t j)) - F.eval0 (R.γ (t i))) :
    (1 - η) * X ≤ (K : ℝ) := by
  let ok : List ℝ → ℝ → Prop :=
    fun w y => BoundedReal.UnitStream w → w.length = R.L → F.Safe δ w y
  let m : ℕ := Nat.ceil X
  have hm1 : 1 ≤ m := Nat.succ_le_of_lt (Nat.ceil_pos.mpr hX)
  have hmX : X ≤ (m : ℝ) := Nat.le_ceil X
  have h1n : 0 ≤ 1 - η := sub_nonneg.mpr hη
  by_cases hm_eq : m = 1
  · have hm1R : X ≤ 1 := by simpa [hm_eq] using hmX
    have hK1 : (1 - η) * (1 : ℝ) ≤ (K : ℝ) := by
      simpa using RandomizedLower.randomized_offline_chain_lower E ok safe (fun _ : Fin 1 => R.γ 0)
        (fun i j hij => False.elim (hij (Fin.ext (by omega))))
    exact (mul_le_mul_of_nonneg_left hm1R h1n).trans hK1
  · have hm2 : 2 ≤ m := by omega
    have hn_lt : ((m - 1 : ℕ) : ℝ) < X := by
      have hsub := Nat.ceil_lt_add_one hX.le
      have hcast : (m : ℝ) = ((m - 1 : ℕ) : ℝ) + 1 := by
        have : m = (m - 1) + 1 := by omega
        conv_lhs => rw [this]
        push_cast; ring
      dsimp only [m] at hcast
      linarith
    obtain ⟨t, ht_mem, hgap⟩ := hgrid hm2 hn_lt
    let words : Fin m → List ℝ := fun i => R.γ (t i)
    have hdisj : ∀ i j : Fin m, i ≠ j → ∀ y, ¬ (ok (words i) y ∧ ok (words j) y) := by
      intro i j hij y ⟨hi, hj⟩
      wlog hlt : i.val < j.val generalizing i j with H
      · exact H j i hij.symm hj hi (by have : i.val ≠ j.val := fun he => hij (Fin.ext he); omega)
      exact safe_disjoint_of_gap (hgap i j hlt) y
        ⟨hi (R.unit _ (ht_mem i)) (R.len _ (ht_mem i)),
         hj (R.unit _ (ht_mem j)) (R.len _ (ht_mem j))⟩
    exact (mul_le_mul_of_nonneg_left hmX h1n).trans
      (RandomizedLower.randomized_offline_chain_lower E ok safe words hdisj)

private theorem neutral_face_rand_fixed_len {F : FilterPair} (R : ExtremalRay F)
    (hneut : R.s1 = R.s0) {δ : ℝ} (hδ : 0 < δ) {η : ℝ} (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = R.L → F.Safe δ w y) η) :
    (1 - η) * (R.s0 / (2 * δ)) ≤ (K : ℝ) := by
  have hs0 : 0 < R.s0 := R.s0_pos
  refine ray_ceil_rand_lower R hη (div_pos hs0 (by linarith)) E safe fun {m} hm2 hn_lt => ?_
  let n : ℕ := m - 1
  have hnR : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hstep : 2 * δ < R.s0 / (n : ℝ) := by
    rw [lt_div_iff₀ hnR]
    have hx := (lt_div_iff₀ (by positivity : 0 < 2 * δ)).mp hn_lt
    linarith
  let t : Fin m → ℝ := fun i => ((n : ℝ) - (i.val : ℝ)) / (n : ℝ)
  have ht_mem (i : Fin m) : t i ∈ Icc (0 : ℝ) 1 := by
    have hi : (i.val : ℝ) ≤ (n : ℝ) := by exact_mod_cast (show i.val ≤ n by omega)
    dsimp only [t]
    exact ⟨div_nonneg (by linarith) hnR.le, (div_le_one hnR).mpr (by linarith [show (0 : ℝ) ≤ i.val by positivity])⟩
  refine ⟨t, ht_mem, fun i j hlt => ?_⟩
  have hdiff_val : (1 : ℝ) ≤ (j.val : ℝ) - (i.val : ℝ) := by
    have hcast : ((i.val + 1 : ℕ) : ℝ) ≤ (j.val : ℝ) := Nat.cast_le.mpr hlt
    push_cast at hcast; linarith
  have hgap_t : 1 / (n : ℝ) ≤ t i - t j := by
    dsimp only [t]; rw [← sub_div]; exact div_le_div_of_nonneg_right (by linarith) hnR.le
  have heval : F.eval1 (R.γ (t j)) - F.eval0 (R.γ (t i)) = F.D + R.s0 * (t i - t j) := by
    rw [R.eval1_eq _ (ht_mem j), R.eval0_eq _ (ht_mem i), hneut]; linarith [R.extremal]
  have hmul : R.s0 / (n : ℝ) ≤ R.s0 * (t i - t j) := by
    calc R.s0 / (n : ℝ) = R.s0 * (1 / (n : ℝ)) := by ring
      _ ≤ R.s0 * (t i - t j) := mul_le_mul_of_nonneg_left hgap_t hs0.le
  linarith

/-- Randomized neutral-face lower bound: when `s1 = s0 > 0`, any `(δ, η)`-safe randomized
offline compressor satisfies `(1 - η) * (s0 / (2 * δ)) ≤ K`. -/
theorem neutral_face_randomized_lower {F : FilterPair} (R : ExtremalRay F)
    (hneut : R.s1 = R.s0) {δ : ℝ} (hδ : 0 < δ) {η : ℝ} (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → F.Safe δ w y) η) :
    (1 - η) * (R.s0 / (2 * δ)) ≤ (K : ℝ) := by
  have safe' : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = R.L → F.Safe δ w y) η := fun w =>
    (offlineFailProb_mono_ok E (fun w y h hw _ => h hw) w).trans (safe w)
  exact neutral_face_rand_fixed_len R hneut hδ hη E safe'

/-- Deterministic neutral-face lower bound: when `s1 = s0 > 0`, any deterministic `δ`-safe
timed offline predictor requires `s0 / (2 * δ) ≤ K`. -/
theorem neutral_face_linear_lower {F : FilterPair} (R : ExtremalRay F)
    (hneut : R.s1 = R.s0) {δ : ℝ} (hδ : 0 < δ) {K : ℕ} (hdet : F.TimedOffline δ K) :
    R.s0 / (2 * δ) ≤ (K : ℝ) := by
  obtain ⟨E, hsafe⟩ := timedOffline_to_randOffline (L := R.L) hdet
  have h := neutral_face_rand_fixed_len R hneut hδ (by norm_num : (0 : ℝ) ≤ 1) E hsafe
  simpa using h

private theorem strict_vertex_rand_fixed_len {F : FilterPair} (R : ExtremalRay F)
    (hstrict : R.s0 < R.s1) {δ : ℝ} (hδ : 0 < δ) {η : ℝ} (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = R.L → F.Safe δ w y) η) :
    (1 - η) * (Real.log (1 + (R.s1 - R.s0) / (2 * δ)) / Real.log (R.s1 / R.s0)) ≤ (K : ℝ) := by
  have hs0 : 0 < R.s0 := R.s0_pos
  let ρ : ℝ := R.s1 / R.s0
  have hρ : 1 < ρ := (one_lt_div hs0).mpr hstrict
  have hρ0 : 0 < ρ := by linarith
  have hlogρ : 0 < Real.log ρ := Real.log_pos hρ
  have harg1 : 1 < 1 + (R.s1 - R.s0) / (2 * δ) := by
    have : 0 < (R.s1 - R.s0) / (2 * δ) := div_pos (by linarith) (by linarith)
    linarith
  refine ray_ceil_rand_lower R hη (div_pos (Real.log_pos harg1) hlogρ) E safe fun {m} hm2 hn_lt => ?_
  let n : ℕ := m - 1
  have hn_pos : 0 < n := by omega
  have hρn_sub : 0 < ρ ^ n - 1 := sub_pos.mpr (one_lt_pow₀ hρ hn_pos.ne')
  have hρn_lt : ρ ^ n < 1 + (R.s1 - R.s0) / (2 * δ) := by
    have hl := (lt_div_iff₀ hlogρ).mp hn_lt
    have hexp := Real.exp_lt_exp.mpr hl
    rwa [← Real.log_pow ρ n, Real.exp_log (pow_pos hρ0 n), Real.exp_log (by linarith)] at hexp
  have hstep : 2 * δ < R.s0 * (ρ - 1) / (ρ ^ n - 1) := by
    have hmul := (lt_div_iff₀ (by positivity : 0 < 2 * δ)).mp
      (by linarith : ρ ^ n - 1 < (R.s1 - R.s0) / (2 * δ))
    have hs1_eq : R.s1 - R.s0 = R.s0 * (ρ - 1) := by dsimp only [ρ]; field_simp [hs0.ne']
    rw [lt_div_iff₀ hρn_sub]; linarith
  let t : ℕ → ℝ := fun k => (ρ ^ k - 1) / (ρ ^ n - 1)
  have ht_mono {k₁ k₂ : ℕ} (hk : k₁ ≤ k₂) : t k₁ ≤ t k₂ :=
    div_le_div_of_nonneg_right (sub_le_sub_right (pow_le_pow_right₀ hρ.le hk) 1) hρn_sub.le
  have ht_mem (k : ℕ) (hk : k ≤ n) : t k ∈ Icc (0 : ℝ) 1 :=
    ⟨div_nonneg (sub_nonneg.mpr (one_le_pow₀ hρ.le)) hρn_sub.le,
     (div_le_one hρn_sub).mpr (sub_le_sub_right (pow_le_pow_right₀ hρ.le hk) 1)⟩
  have ht_step (k : ℕ) : t (k + 1) - ρ * t k = (ρ - 1) / (ρ ^ n - 1) := by
    dsimp only [t]; rw [pow_succ']; field_simp [hρn_sub.ne']; ring
  refine ⟨fun i => t (n - i.val), fun i => ht_mem _ (Nat.sub_le _ _), fun i j hlt => ?_⟩
  let q : ℕ := n - i.val - 1
  have hqi : n - i.val = q + 1 := by omega
  have htle : t (n - j.val) ≤ t q := ht_mono (by omega)
  have ht_comb : (ρ - 1) / (ρ ^ n - 1) ≤ t (n - i.val) - ρ * t (n - j.val) := by
    rw [hqi]; have hmul := mul_le_mul_of_nonneg_left htle hρ0.le; linarith [ht_step q]
  have hs1ρ : R.s1 = R.s0 * ρ := by dsimp only [ρ]; field_simp [hs0.ne']
  have heval : F.eval1 (R.γ (t (n - j.val))) - F.eval0 (R.γ (t (n - i.val))) =
      F.D + R.s0 * (t (n - i.val) - ρ * t (n - j.val)) := by
    rw [R.eval1_eq _ (ht_mem _ (Nat.sub_le _ _)), R.eval0_eq _ (ht_mem _ (Nat.sub_le _ _)), hs1ρ]
    linarith [R.extremal]
  have hmul := mul_le_mul_of_nonneg_left ht_comb hs0.le
  rw [← mul_div_assoc] at hmul
  linarith

/-- Randomized strict-vertex lower bound: when `0 < s0 < s1`, any `(δ, η)`-safe randomized
offline compressor satisfies `(1 - η) * ln(1 + (s1 - s0)/(2δ)) / ln(s1 / s0) ≤ K`. -/
theorem strict_vertex_randomized_lower {F : FilterPair} (R : ExtremalRay F)
    (hstrict : R.s0 < R.s1) {δ : ℝ} (hδ : 0 < δ) {η : ℝ} (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → F.Safe δ w y) η) :
    (1 - η) * (Real.log (1 + (R.s1 - R.s0) / (2 * δ)) / Real.log (R.s1 / R.s0)) ≤ (K : ℝ) := by
  have safe' : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = R.L → F.Safe δ w y) η := fun w =>
    (offlineFailProb_mono_ok E (fun w y h hw _ => h hw) w).trans (safe w)
  exact strict_vertex_rand_fixed_len R hstrict hδ hη E safe'

/-- Deterministic strict-vertex lower bound: when `0 < s0 < s1`, any deterministic `δ`-safe
timed offline predictor requires `ln(1 + (s1 - s0)/(2δ)) / ln(s1 / s0) ≤ K`. -/
theorem strict_vertex_log_lower {F : FilterPair} (R : ExtremalRay F)
    (hstrict : R.s0 < R.s1) {δ : ℝ} (hδ : 0 < δ) {K : ℕ} (hdet : F.TimedOffline δ K) :
    Real.log (1 + (R.s1 - R.s0) / (2 * δ)) / Real.log (R.s1 / R.s0) ≤ (K : ℝ) := by
  obtain ⟨E, hsafe⟩ := timedOffline_to_randOffline (L := R.L) hdet
  have h := strict_vertex_rand_fixed_len R hstrict hδ (by norm_num : (0 : ℝ) ≤ 1) E hsafe
  simpa using h

/-- Continuous geometric unification between strict vertices (`ρ = s1 / s0 > 1`) and
neutral faces (`ρ = 1`): `ln(1 + s0 * (ρ - 1) / (2 * δ)) / ln ρ → s0 / (2 * δ)` as `ρ ↓ 1`. -/
theorem slope_ratio_limit_unification {s0 δ : ℝ} (_hs0 : 0 < s0) (_hδ : 0 < δ) :
    Tendsto (fun ρ : ℝ => Real.log (1 + s0 * (ρ - 1) / (2 * δ)) / Real.log ρ)
      (𝓝[>] (1 : ℝ)) (𝓝 (s0 / (2 * δ))) := by
  let c : ℝ := s0 / (2 * δ)
  let f : ℝ → ℝ := fun ρ => Real.log (1 + c * (ρ - 1))
  have hf1 : f 1 = 0 := by simp [f]
  have hfderiv : HasDerivAt f c 1 := by
    have hl : HasDerivAt (fun ρ : ℝ => 1 + c * (ρ - 1)) c 1 := by
      have h := (((hasDerivAt_id (1 : ℝ)).sub_const 1).const_mul c).const_add 1
      simpa using h
    have hlog := hl.log (by norm_num : (1 + c * ((1 : ℝ) - 1)) ≠ 0)
    simpa [f] using hlog
  have hgderiv : HasDerivAt Real.log 1 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).log (by norm_num : (1 : ℝ) ≠ 0)
  have hf_slope : Tendsto (fun ρ : ℝ => (f ρ - f 1) / (ρ - 1)) (𝓝[>] (1 : ℝ)) (𝓝 c) := by
    have hs := (hasDerivAt_iff_tendsto_slope.mp hfderiv).mono_left
      (nhdsWithin_mono (1 : ℝ) (fun (x : ℝ) (hx : x ∈ Ioi (1 : ℝ)) => ne_of_gt hx))
    exact hs.congr (fun ρ => by simp [slope, div_eq_inv_mul])
  have hg_slope : Tendsto (fun ρ : ℝ => (Real.log ρ - Real.log 1) / (ρ - 1))
      (𝓝[>] (1 : ℝ)) (𝓝 1) := by
    have hs := (hasDerivAt_iff_tendsto_slope.mp hgderiv).mono_left
      (nhdsWithin_mono (1 : ℝ) (fun (x : ℝ) (hx : x ∈ Ioi (1 : ℝ)) => ne_of_gt hx))
    exact hs.congr (fun ρ => by simp [slope, div_eq_inv_mul])
  have hquot : Tendsto (fun ρ : ℝ => ((f ρ - f 1) / (ρ - 1)) / ((Real.log ρ - Real.log 1) / (ρ - 1)))
      (𝓝[>] (1 : ℝ)) (𝓝 (c / 1)) := hf_slope.div hg_slope one_ne_zero
  rw [div_one] at hquot
  refine hquot.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with ρ hρ
  have hne : ρ - 1 ≠ 0 := sub_ne_zero.mpr (ne_of_gt hρ)
  rw [hf1, Real.log_one, sub_zero, sub_zero, div_div_div_cancel_right₀ hne]
  dsimp only [f, c]
  ring_nf

/-! ## Concrete instantiations: RC exponential filters, general lag-1 kernels, and power-law -/

section ConcreteInstantiations

/-- `FilterPair` for exponential filters on parameter interval `[l, h]` with peak `k`. -/
def rcFilterPair {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) : FilterPair where
  w0 j := RC.tap h j
  w1 j := RC.tap l j
  w0_nonneg j := mul_nonneg (by linarith) (pow_nonneg (by linarith) j)
  w1_nonneg j := mul_nonneg (by linarith) (pow_nonneg hl.le j)
  D := h ^ k - l ^ k
  D_nonneg := sub_nonneg.mpr (pow_le_pow_left₀ hl.le lh.le k)
  diam_le w hw := by
    rw [← BoundedReal.rcRealEval_sum l w, ← BoundedReal.rcRealEval_sum h w]
    exact BoundedReal.rcRealEval_diameter hl lh hh pk hw ⟨lh.le, le_rfl⟩ ⟨le_rfl, lh.le⟩

private lemma rcStrictVertex_eval (z : ℝ) {k : ℕ} (hk : 1 ≤ k) (t : ℝ) :
    ∑ j ∈ Finset.range (List.replicate (k - 1) (1 : ℝ) ++ [1 - t]).length,
      RC.tap z j * BoundedReal.recentReal (List.replicate (k - 1) (1 : ℝ) ++ [1 - t]) j =
    (1 - z ^ k) - (1 - z) * t := by
  rw [← BoundedReal.rcRealEval_sum, BoundedReal.rcRealEval_append]
  simp only [List.length_singleton, pow_one, BoundedReal.rcRealEval_singleton,
    BoundedReal.rcRealEval_replicate]
  have hpow : z * (1 - z ^ (k - 1)) = z - z ^ k := by
    rw [mul_sub, mul_one, ← pow_succ', show k - 1 + 1 = k by omega]
  linarith

/-- Extremal strict-vertex ray for relaxation filters with `k ≥ 1`: varies the newest sample
`u_{L-1} = 1 - t` after `k - 1` ones (`s0 = 1 - h < 1 - l = s1`). -/
def rcStrictVertexRay {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (hk : 1 ≤ k) (pk : RCFull.Peak l h k) :
    ExtremalRay (rcFilterPair hl lh hh pk) where
  L := k
  γ t := List.replicate (k - 1) 1 ++ [1 - t]
  c0 := 1 - h ^ k
  c1 := 1 - l ^ k
  s0 := 1 - h
  s1 := 1 - l
  unit t ht := BoundedReal.unitStream_append
    (BoundedReal.unitStream_replicate ⟨zero_le_one, le_rfl⟩)
    (BoundedReal.unitStream_replicate (n := 1) ⟨by linarith [ht.2], by linarith [ht.1]⟩)
  len t _ := by simp; omega
  eval0_eq t _ := rcStrictVertex_eval h hk t
  eval1_eq t _ := rcStrictVertex_eval l hk t
  extremal := by dsimp [rcFilterPair]; ring
  s0_pos := by linarith
  s0_le_s1 := by linarith

private lemma rcNeutralFace_eval (z : ℝ) (k : ℕ) (t : ℝ) :
    ∑ j ∈ Finset.range ([1 - t] ++ List.replicate k (1 : ℝ)).length,
      RC.tap z j * BoundedReal.recentReal ([1 - t] ++ List.replicate k (1 : ℝ)) j =
    (1 - z ^ k + RC.tap z k) - RC.tap z k * t := by
  rw [← BoundedReal.rcRealEval_sum, BoundedReal.rcRealEval_append]
  simp only [List.length_replicate, BoundedReal.rcRealEval_replicate, one_mul,
    BoundedReal.rcRealEval_singleton]
  unfold RC.tap
  ring

/-- Neutral-face ray for relaxation filters at a tied peak `h^k - l^k = h^(k+1) - l^(k+1)`:
varies lag `k` (`s0 = s1 = (1 - l) * l^k`). -/
def rcNeutralFaceRay {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) (htie : h ^ k - l ^ k = h ^ (k + 1) - l ^ (k + 1)) :
    ExtremalRay (rcFilterPair hl lh hh pk) where
  L := k + 1
  γ t := [1 - t] ++ List.replicate k 1
  c0 := 1 - h ^ k + RC.tap h k
  c1 := 1 - l ^ k + RC.tap l k
  s0 := RC.tap h k
  s1 := RC.tap l k
  unit t ht := BoundedReal.unitStream_append
    (BoundedReal.unitStream_replicate (n := 1) ⟨by linarith [ht.2], by linarith [ht.1]⟩)
    (BoundedReal.unitStream_replicate ⟨zero_le_one, le_rfl⟩)
  len t _ := by simp
  eval0_eq t _ := rcNeutralFace_eval h k t
  eval1_eq t _ := rcNeutralFace_eval l k t
  extremal := by
    dsimp only [rcFilterPair]
    unfold RC.tap
    have hp1 : h ^ (k + 1) = h ^ k * h := pow_succ h k
    have hp2 : l ^ (k + 1) = l ^ k * l := pow_succ l k
    linarith
  s0_pos := mul_pos (by linarith) (pow_pos (by linarith) k)
  s0_le_s1 := by
    unfold RC.tap
    have hp1 : h ^ (k + 1) = h ^ k * h := pow_succ h k
    have hp2 : l ^ (k + 1) = l ^ k * l := pow_succ l k
    linarith

private lemma rc_safe_iff_realValid {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) {δ : ℝ} (w : List ℝ) (y : ℝ) :
    BoundedReal.RealValid l h ((h ^ k - l ^ k) / 2 + δ) w y →
    (rcFilterPair hl lh hh pk).Safe δ w y := by
  intro hv
  refine ⟨?_, ?_⟩
  · dsimp only [FilterPair.eval0, rcFilterPair]
    rw [← BoundedReal.rcRealEval_sum]
    exact hv h ⟨lh.le, le_rfl⟩
  · dsimp only [FilterPair.eval1, rcFilterPair]
    rw [← BoundedReal.rcRealEval_sum]
    exact hv l ⟨le_rfl, lh.le⟩

/-- Randomized logarithmic lower bound for RC real-input offline compression via `ExtremalGeometry`. -/
theorem rc_real_randomized_log_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (hk : 1 ≤ k) (pk : RCFull.Peak l h k) {δ η : ℝ} (hδ : 0 < δ) (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → BoundedReal.RealValid l h ((h ^ k - l ^ k) / 2 + δ) w y) η) :
    (1 - η) * (Real.log (1 + (h - l) / (2 * δ)) / Real.log ((1 - l) / (1 - h))) ≤ (K : ℝ) := by
  let F := rcFilterPair hl lh hh pk
  let R := rcStrictVertexRay hl lh hh hk pk
  have hs0 : R.s0 = 1 - h := rfl
  have hs1 : R.s1 = 1 - l := rfl
  have hstrict : R.s0 < R.s1 := by rw [hs0, hs1]; linarith
  have safeF : RandomizedLower.RandOfflineSafe E (fun w y => BoundedReal.UnitStream w → F.Safe δ w y) η :=
    fun w => (offlineFailProb_mono_ok E (fun w y hi hw =>
      rc_safe_iff_realValid hl lh hh pk w y (hi hw)) w).trans (safe w)
  have hlow := strict_vertex_randomized_lower R hstrict hδ hη E safeF
  rw [hs0, hs1] at hlow
  have hdiff : (1 - l) - (1 - h) = h - l := by ring
  rwa [hdiff] at hlow

/-- Randomized linear `Ω(1/δ)` lower bound at any RC tied peak `h^k - l^k = h^(k+1) - l^(k+1)`. -/
theorem rc_real_tied_peak_randomized_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) (htie : h ^ k - l ^ k = h ^ (k + 1) - l ^ (k + 1))
    {δ η : ℝ} (hδ : 0 < δ) (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → BoundedReal.RealValid l h ((h ^ k - l ^ k) / 2 + δ) w y) η) :
    (1 - η) * (((1 - l) * l ^ k) / (2 * δ)) ≤ (K : ℝ) := by
  let F := rcFilterPair hl lh hh pk
  let R := rcNeutralFaceRay hl lh hh pk htie
  have hs0 : R.s0 = (1 - h) * h ^ k := rfl
  have hs1 : R.s1 = (1 - l) * l ^ k := rfl
  have hneut : R.s1 = R.s0 := by
    rw [hs0, hs1]
    have hp1 : h ^ (k + 1) = h ^ k * h := pow_succ h k
    have hp2 : l ^ (k + 1) = l ^ k * l := pow_succ l k
    linarith
  have safeF : RandomizedLower.RandOfflineSafe E (fun w y => BoundedReal.UnitStream w → F.Safe δ w y) η :=
    fun w => (offlineFailProb_mono_ok E (fun w y hi hw =>
      rc_safe_iff_realValid hl lh hh pk w y (hi hw)) w).trans (safe w)
  have h := neutral_face_randomized_lower R hneut hδ hη E safeF
  rwa [← hneut, hs1] at h

/-- `FilterPair` attached to any lag-1 monotone single-crossing `GeneralKernel.KernelFamily`. -/
def kernelFilterPair {a b : ℝ} (K : GeneralKernel.KernelFamily a b) (hk : K.k = 1) :
    FilterPair where
  w0 j := K.weight a j
  w1 j := K.weight b j
  w0_nonneg j := K.weight_nonneg ⟨le_rfl, K.hab.le⟩ j
  w1_nonneg j := K.weight_nonneg ⟨K.hab.le, le_rfl⟩ j
  D := K.S a 1 - K.S b 1
  D_nonneg := by
    have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
    linarith [(K.S_above_k ha (by omega : K.k ≤ 1)).1]
  diam_le w hw := by
    have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
    have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
    let D := K.S a 1 - K.S b 1
    have hD_nn : 0 ≤ D := by linarith [(K.S_above_k ha (by omega : K.k ≤ 1)).1]
    cases hn : w.length with
    | zero => simpa [sub_nonneg] using (K.S_above_k ha (by omega : K.k ≤ 1)).1
    | succ m =>
      let u := BoundedReal.recentReal w
      have hu (j : ℕ) : u j ∈ Icc (0 : ℝ) 1 := BoundedReal.recentReal_bounds hw j
      have h0_eq : K.weight b 0 - K.weight a 0 = D := by
        unfold GeneralKernel.KernelFamily.weight
        rw [K.S_zero b hb, K.S_zero a ha]
        dsimp only [D]
        ring
      have hsplit (θ : ℝ) :
          (∑ j ∈ Finset.range (m + 1), K.weight θ j * u j) =
            K.weight θ 0 * u 0 + ∑ j ∈ Finset.range m, K.weight θ (j + 1) * u (j + 1) := by
        rw [Finset.sum_range_succ']
        ring
      rw [hsplit b, hsplit a]
      let A : ℝ := (K.weight b 0 - K.weight a 0) * u 0
      let B : ℝ := ∑ j ∈ Finset.range m, (K.weight a (j + 1) - K.weight b (j + 1)) * u (j + 1)
      have hdiff :
          (∑ j ∈ Finset.range m, K.weight b (j + 1) * u (j + 1)) -
          (∑ j ∈ Finset.range m, K.weight a (j + 1) * u (j + 1)) = -B := by
        dsimp only [B]
        rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
      have heq_sub :
          (K.weight b 0 * u 0 + ∑ j ∈ Finset.range m, K.weight b (j + 1) * u (j + 1)) -
          (K.weight a 0 * u 0 + ∑ j ∈ Finset.range m, K.weight a (j + 1) * u (j + 1)) = A - B := by
        dsimp only [A]
        linarith [hdiff]
      have hA_lo : 0 ≤ A := by
        dsimp only [A]; rw [h0_eq]; exact mul_nonneg hD_nn (hu 0).1
      have hA_hi : A ≤ D := by
        dsimp only [A]; rw [h0_eq]; exact mul_le_of_le_one_right hD_nn (hu 0).2
      have hw_ge (j : ℕ) : K.weight b (j + 1) ≤ K.weight a (j + 1) :=
        (K.above_cross (j + 1) (by omega : K.k ≤ j + 1) a ha).1
      have hB_lo : 0 ≤ B := Finset.sum_nonneg fun j _ =>
        mul_nonneg (sub_nonneg.mpr (hw_ge j)) (hu (j + 1)).1
      have hB_hi : B ≤ D := by
        have hle_sum : B ≤ ∑ j ∈ Finset.range m, (K.weight a (j + 1) - K.weight b (j + 1)) :=
          Finset.sum_le_sum fun j _ => mul_le_of_le_one_right (sub_nonneg.mpr (hw_ge j)) (hu (j + 1)).2
        have hshift (θ : ℝ) :
            ∑ j ∈ Finset.range m, K.weight θ (j + 1) = K.S θ 1 - K.S θ (m + 1) := by
          have h := K.sum_weight_ico θ (by omega : 1 ≤ m + 1)
          rw [← h]
          rw [Finset.sum_Ico_eq_sum_range]
          have hm1 : m + 1 - 1 = m := by omega
          rw [hm1]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Nat.add_comm 1 j]
        have hsum_eq : ∑ j ∈ Finset.range m, (K.weight a (j + 1) - K.weight b (j + 1)) =
            D - (K.S a (m + 1) - K.S b (m + 1)) := by
          rw [Finset.sum_sub_distrib, hshift a, hshift b]
          dsimp only [D]
          ring
        have hSm := (K.S_above_k ha (by omega : K.k ≤ m + 1)).1
        linarith
      rw [heq_sub]
      exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Length-1 extremal vertex ray for any lag-1 `KernelFamily` satisfying `K.S b 1 < K.S a 1 < 1`. -/
def kernelStrictVertexRay {a b : ℝ} (K : GeneralKernel.KernelFamily a b) (hk : K.k = 1)
    (hSa1 : K.S a 1 < 1) (hSab : K.S b 1 < K.S a 1) :
    ExtremalRay (kernelFilterPair K hk) where
  L := 1
  γ t := [1 - t]
  c0 := 1 - K.S a 1
  c1 := 1 - K.S b 1
  s0 := 1 - K.S a 1
  s1 := 1 - K.S b 1
  unit t ht := BoundedReal.unitStream_replicate (n := 1) ⟨by linarith [ht.2], by linarith [ht.1]⟩
  len t _ := rfl
  eval0_eq t _ := by
    dsimp only [FilterPair.eval0, kernelFilterPair]
    simp only [List.length_singleton, Finset.sum_range_one, BoundedReal.recentReal,
      List.reverse_singleton, List.getElem?_cons_zero, Option.getD_some,
      GeneralKernel.KernelFamily.weight]
    rw [K.S_zero a ⟨le_rfl, K.hab.le⟩]
    ring
  eval1_eq t _ := by
    dsimp only [FilterPair.eval1, kernelFilterPair]
    simp only [List.length_singleton, Finset.sum_range_one, BoundedReal.recentReal,
      List.reverse_singleton, List.getElem?_cons_zero, Option.getD_some,
      GeneralKernel.KernelFamily.weight]
    rw [K.S_zero b ⟨K.hab.le, le_rfl⟩]
    ring
  extremal := by dsimp [kernelFilterPair]; ring
  s0_pos := by linarith
  s0_le_s1 := by linarith

/-- Real-input `FilterPair` for backward-decay power-law filters on `[a, b]` (`2 ≤ a < b`). -/
def powerLawFilterPair {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) : FilterPair :=
  kernelFilterPair (GeneralKernel.powerLawFamily ha hab) rfl

/-- Safe prediction over `[0, 1]^*` for power-law `[a, b]` endpoints at excess `δ`. -/
def PowerLawRealSafe (a b δ : ℝ) (w : List ℝ) (y : ℝ) : Prop :=
  let D := (2 : ℝ) ^ (-a) - (2 : ℝ) ^ (-b)
  |∑ j ∈ Finset.range w.length, PowerLaw.powerWeight a j * BoundedReal.recentReal w j - y| ≤ D / 2 + δ ∧
  |∑ j ∈ Finset.range w.length, PowerLaw.powerWeight b j * BoundedReal.recentReal w j - y| ≤ D / 2 + δ

private theorem powerLaw_S_lt {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    let K := GeneralKernel.powerLawFamily ha hab
    K.S a 1 < 1 ∧ K.S b 1 < K.S a 1 := by
  intro K
  have hSa : K.S a 1 = (2 : ℝ) ^ (-a) := by
    change PowerLaw.tail a 1 = (2 : ℝ) ^ (-a)
    simp [PowerLaw.tail]; norm_num
  have hSb : K.S b 1 = (2 : ℝ) ^ (-b) := by
    change PowerLaw.tail b 1 = (2 : ℝ) ^ (-b)
    simp [PowerLaw.tail]; norm_num
  rw [hSa, hSb]
  refine ⟨?_, Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 2) (by linarith : -b < -a)⟩
  calc (2 : ℝ) ^ (-a) < (2 : ℝ) ^ (0 : ℝ) :=
        Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 2) (by linarith : -a < 0)
    _ = 1 := Real.rpow_zero 2

private lemma powerlaw_realSafe_to_filterPair {a b δ : ℝ} (ha : 2 ≤ a) (hab : a < b)
    {w : List ℝ} {y : ℝ} (hsw : PowerLawRealSafe a b δ w y) :
    (powerLawFilterPair ha hab).Safe δ w y := by
  have hta : PowerLaw.tail a 1 = (2 : ℝ) ^ (-a) := by simp [PowerLaw.tail]; norm_num
  have htb : PowerLaw.tail b 1 = (2 : ℝ) ^ (-b) := by simp [PowerLaw.tail]; norm_num
  simpa [powerLawFilterPair, kernelFilterPair, FilterPair.Safe, FilterPair.eval0,
    FilterPair.eval1, GeneralKernel.KernelFamily.weight, GeneralKernel.powerLawFamily,
    PowerLaw.powerWeight, PowerLawRealSafe, hta, htb] using hsw

private theorem powerlaw_real_rand_fixed_len {a b : ℝ} (ha : 2 ≤ a) (hab : a < b)
    {δ η : ℝ} (hδ : 0 < δ) (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = 1 → (powerLawFilterPair ha hab).Safe δ w y) η) :
    (1 - η) * (Real.log (1 + ((2 : ℝ) ^ (-a) - (2 : ℝ) ^ (-b)) / (2 * δ)) /
      Real.log ((1 - (2 : ℝ) ^ (-b)) / (1 - (2 : ℝ) ^ (-a)))) ≤ (K : ℝ) := by
  let KF := GeneralKernel.powerLawFamily ha hab
  have hlt := powerLaw_S_lt ha hab
  let R := kernelStrictVertexRay KF rfl hlt.1 hlt.2
  have hSa : KF.S a 1 = (2 : ℝ) ^ (-a) := by
    change PowerLaw.tail a 1 = _; simp [PowerLaw.tail]; norm_num
  have hSb : KF.S b 1 = (2 : ℝ) ^ (-b) := by
    change PowerLaw.tail b 1 = _; simp [PowerLaw.tail]; norm_num
  have hs0 : R.s0 = 1 - (2 : ℝ) ^ (-a) := by change 1 - KF.S a 1 = _; rw [hSa]
  have hs1 : R.s1 = 1 - (2 : ℝ) ^ (-b) := by change 1 - KF.S b 1 = _; rw [hSb]
  have hstrict : R.s0 < R.s1 := by
    rw [hs0, hs1]
    linarith [Real.rpow_lt_rpow_of_exponent_lt (by norm_num : (1 : ℝ) < 2) (by linarith : -b < -a)]
  have hlow := strict_vertex_rand_fixed_len R hstrict hδ hη E safe
  rw [hs0, hs1] at hlow
  have hdiff : (1 - (2 : ℝ) ^ (-b)) - (1 - (2 : ℝ) ^ (-a)) = (2 : ℝ) ^ (-a) - (2 : ℝ) ^ (-b) := by ring
  rwa [hdiff] at hlow

/-- Deterministic offline logarithmic barrier for power-law filters `[a, b]` (`2 ≤ a < b`)
over continuous streams `u_t ∈ [0, 1]`. -/
theorem powerlaw_real_offline_log_lower {a b : ℝ} (ha : 2 ≤ a) (hab : a < b)
    {δ : ℝ} (hδ : 0 < δ) {K : ℕ}
    (enc : List ℝ → Fin K) (dec : ℕ → Fin K → ℝ)
    (safe : ∀ w, BoundedReal.UnitStream w → PowerLawRealSafe a b δ w (dec w.length (enc w))) :
    Real.log (1 + ((2 : ℝ) ^ (-a) - (2 : ℝ) ^ (-b)) / (2 * δ)) /
      Real.log ((1 - (2 : ℝ) ^ (-b)) / (1 - (2 : ℝ) ^ (-a))) ≤ (K : ℝ) := by
  have hdet : (powerLawFilterPair ha hab).TimedOffline δ K :=
    ⟨enc, dec, fun w hw => powerlaw_realSafe_to_filterPair ha hab (safe w hw)⟩
  obtain ⟨E, hsafe⟩ := timedOffline_to_randOffline (L := 1) hdet
  simpa using powerlaw_real_rand_fixed_len ha hab hδ (by norm_num : (0 : ℝ) ≤ 1) E hsafe

/-- Randomized offline logarithmic barrier for power-law filters `[a, b]` (`2 ≤ a < b`)
over continuous streams `u_t ∈ [0, 1]`. -/
theorem powerlaw_real_randomized_lower {a b : ℝ} (ha : 2 ≤ a) (hab : a < b)
    {δ η : ℝ} (hδ : 0 < δ) (hη : η ≤ 1)
    {K : ℕ} {Rcoin : Type} [Fintype Rcoin] (E : RandomizedLower.RandOffline K Rcoin ℝ ℝ)
    (safe : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → PowerLawRealSafe a b δ w y) η) :
    (1 - η) * (Real.log (1 + ((2 : ℝ) ^ (-a) - (2 : ℝ) ^ (-b)) / (2 * δ)) /
      Real.log ((1 - (2 : ℝ) ^ (-b)) / (1 - (2 : ℝ) ^ (-a)))) ≤ (K : ℝ) := by
  have safeF : RandomizedLower.RandOfflineSafe E
      (fun w y => BoundedReal.UnitStream w → w.length = 1 → (powerLawFilterPair ha hab).Safe δ w y) η :=
    fun w => (offlineFailProb_mono_ok E (fun w y hi hw _ =>
      powerlaw_realSafe_to_filterPair ha hab (hi hw)) w).trans (safe w)
  exact powerlaw_real_rand_fixed_len ha hab hδ hη E safeF

end ConcreteInstantiations

end
end ExtremalGeometry
