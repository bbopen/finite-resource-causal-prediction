import CausalCore
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

namespace FilterDiameter

section FiniteWindow
variable {I : Type*} [Fintype I]

def part (g : I → ℝ) (u : I → Bool) := ∑ j, if u j then g j else 0

/-- A pair of normalized filters, with independent older binary pasts.
The high past is filled with ones and the low past with zeros. -/
theorem window_overlap (g f : I → ℝ) :
    IsGreatest (Set.range (fun u : I → Bool => 1-(∑ j, g j)+part g u-part f u))
      (1-∑ j, min (g j) (f j)) := by
  classical
  have identity (u : I → Bool) :
      1-(∑ j, g j)+part g u-part f u = 1-∑ j, if u j then f j else g j := by
    have each (j : I) : g j-(if u j then g j else 0)+(if u j then f j else 0) =
        (if u j then f j else g j) := by cases u j <;> simp
    rw [← funext each]
    simp only [Finset.sum_add_distrib,Finset.sum_sub_distrib,part]
    ring
  constructor
  · refine ⟨fun j => decide (f j ≤ g j),?_⟩
    dsimp only
    rw [identity]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    by_cases h : f j ≤ g j
    · simp [h]
    · simp [h,min_eq_left (le_of_not_ge h)]
  · rintro _ ⟨u,rfl⟩
    dsimp only
    rw [identity]
    apply sub_le_sub_left
    apply Finset.sum_le_sum
    intro j _
    cases u j <;> simp

/-- Exact minimax for a family whose pointwise lower envelope is realized
by two parameter values. A free entering tail can fill its residual mass. -/
theorem window_minimax {Z : Type*} (g : Z → I → ℝ) (a b : Z)
    (mass : ∀ z, (∑ j, g z j) ≤ 1)
    (env : ∀ z j, min (g a j) (g b j) ≤ g z j) (e : ℝ) :
    (∃ decode : (I → Bool) → ℝ, ∀ u z y,
      part (g z) u ≤ y → y ≤ part (g z) u + (1-∑ j, g z j) → |y-decode u| ≤ e) ↔
    (1-∑ j, min (g a j) (g b j))/2 ≤ e := by
  let c := fun j => min (g a j) (g b j)
  constructor
  · rintro ⟨dec,safe⟩
    obtain ⟨u,eq⟩ := (window_overlap (g a) (g b)).1
    dsimp only at eq
    have l := (abs_le.mp (safe u b _ le_rfl (by linarith [mass b]))).1
    have h := (abs_le.mp (safe u a _ (by linarith [mass a]) le_rfl)).2
    linarith
  · intro rad
    refine ⟨fun u => part c u+(1-∑ j, c j)/2,?_⟩
    intro u z y lo hi
    have lower : part c u ≤ part (g z) u := by
      apply Finset.sum_le_sum
      intro j _
      cases u j <;> simp [env,c]
    have upper : (∑ j, c j)-part c u ≤ (∑ j, g z j)-part (g z) u := by
      simp only [part,← Finset.sum_sub_distrib]
      apply Finset.sum_le_sum
      intro j _
      cases u j <;> simp [env,c]
    change (1-∑ j, c j)/2 ≤ e at rad
    exact abs_le.mpr ⟨by linarith,by linarith⟩

end FiniteWindow

/-! ## General normalized positive-filter overlap (prior to single crossing)

Mechanizes the pairwise overlap characterizations for arbitrary families of
normalized nonnegative impulse responses `g : Θ → ℕ → ℝ` (`g θ j ≥ 0`,
`HasSum (g θ) 1`) on finite chronological binary words `w : List Bool`:
1. Full-history overlap diameter `D = ⨆ (θ, φ), ∑' j, max (g θ j - g φ j) 0`
   (`full_history_overlap_diam`) and exact minimax floor `D / 2`
   (`full_history_overlap_minimax`).
2. Sliding-window overlap diameter `2 e_m^* = ⨆ (θ, φ), (1 - ∑ j < m, min (g θ j) (g φ j))`
   and exact timed and untimed sliding-window minimax characterizations
   (`sliding_window_overlap_minimax`, `sliding_window_overlap_minimax_untimed`).
-/

section NormalizedOverlap
noncomputable section
open Classical Filter Topology Set Checkpoint

/-- Chronological binary convolution with zero padding before startup. -/
def evalWord (g : ℕ → ℝ) (w : List Bool) : ℝ :=
  ∑ j ∈ Finset.range w.length, if Checkpoint.recentFirst w j then g j else 0

/-- Pairwise positive-part impulse difference `∑_{j ≥ 0} (g_θ(j) - g_φ(j))_+`. -/
def pairPosDiff {Θ : Type*} (g : Θ → ℕ → ℝ) (θ φ : Θ) : ℝ :=
  ∑' j : ℕ, max (g θ j - g φ j) 0

/-- Full-history overlap diameter `D = sup_{θ, φ} ∑_{j ≥ 0} (g_θ(j) - g_φ(j))_+`. -/
def overlapDiam {Θ : Type*} (g : Θ → ℕ → ℝ) : ℝ :=
  ⨆ p : Θ × Θ, pairPosDiff g p.1 p.2

/-- Pairwise length-`m` sliding-window overlap gap `1 - ∑_{j < m} min(g_θ(j), g_φ(j))`. -/
def pairWindowGap {Θ : Type*} (g : Θ → ℕ → ℝ) (m : ℕ) (θ φ : Θ) : ℝ :=
  1 - ∑ j ∈ Finset.range m, min (g θ j) (g φ j)

/-- Length-`m` sliding-window overlap diameter `sup_{θ, φ} (1 - ∑_{j < m} min(g_θ(j), g_φ(j)))`. -/
def windowOverlapDiam {Θ : Type*} (g : Θ → ℕ → ℝ) (m : ℕ) : ℝ :=
  ⨆ p : Θ × Θ, pairWindowGap g m p.1 p.2

theorem evalWord_eq_range (g : ℕ → ℝ) (w : List Bool) {L : ℕ} (hL : w.length ≤ L) :
    evalWord g w = ∑ j ∈ Finset.range L, if Checkpoint.recentFirst w j then g j else 0 := by
  unfold evalWord
  apply Finset.sum_subset (Finset.range_mono hL)
  intro j _ hj
  have hge : w.length ≤ j := Nat.le_of_not_gt (Finset.mem_range.not.mp hj)
  simp [Checkpoint.recentFirst_ge_length hge]

theorem sum_range_le_one {g : ℕ → ℝ} (hnn : ∀ j, 0 ≤ g j) (hsum : HasSum g 1) (n : ℕ) :
    ∑ j ∈ Finset.range n, g j ≤ 1 := by
  rw [← hsum.tsum_eq]
  exact Summable.sum_le_tsum (Finset.range n) (fun j _ => hnn j) hsum.summable

theorem evalWord_nonneg {g : ℕ → ℝ} (hnn : ∀ j, 0 ≤ g j) (w : List Bool) :
    0 ≤ evalWord g w :=
  Finset.sum_nonneg fun j _ => by split <;> [exact hnn j; exact le_rfl]

theorem evalWord_le_one {g : ℕ → ℝ} (hnn : ∀ j, 0 ≤ g j) (hsum : HasSum g 1) (w : List Bool) :
    evalWord g w ≤ 1 := by
  have hle : evalWord g w ≤ ∑ j ∈ Finset.range w.length, g j :=
    Finset.sum_le_sum fun j _ => by split <;> [exact le_rfl; exact hnn j]
  exact hle.trans (sum_range_le_one hnn hsum w.length)

theorem summable_posDiff {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (θ φ : Θ) :
    Summable (fun j : ℕ => max (g θ j - g φ j) 0) :=
  Summable.of_nonneg_of_le (fun _ => le_max_right _ _)
    (fun j => max_le (by linarith [hnn φ j]) (hnn θ j)) (hsum θ).summable

theorem summable_min {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (θ φ : Θ) :
    Summable (fun j : ℕ => min (g θ j) (g φ j)) :=
  Summable.of_nonneg_of_le (fun j => le_min (hnn θ j) (hnn φ j))
    (fun j => min_le_left _ _) (hsum θ).summable

theorem pairPosDiff_nonneg {Θ : Type*} (g : Θ → ℕ → ℝ) (θ φ : Θ) :
    0 ≤ pairPosDiff g θ φ :=
  tsum_nonneg fun _ => le_max_right _ _

theorem pairPosDiff_le_one {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (θ φ : Θ) :
    pairPosDiff g θ φ ≤ 1 := by
  rw [pairPosDiff, ← (hsum θ).tsum_eq]
  exact (summable_posDiff g hnn hsum θ φ).tsum_le_tsum
    (fun j => max_le (by linarith [hnn φ j]) (hnn θ j)) (hsum θ).summable

private lemma max_sub_add_min (x y : ℝ) : max (x - y) 0 + min x y = x := by
  rcases le_total y x with h | h
  · rw [max_eq_left (sub_nonneg.mpr h), min_eq_right h]; ring
  · rw [max_eq_right (sub_nonpos.mpr h), min_eq_left h]; ring

theorem pairPosDiff_eq_one_sub_min {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (θ φ : Θ) :
    pairPosDiff g θ φ = 1 - ∑' j : ℕ, min (g θ j) (g φ j) := by
  have hadd := (summable_posDiff g hnn hsum θ φ).tsum_add (summable_min g hnn hsum θ φ)
  simp_rw [max_sub_add_min] at hadd
  rw [(hsum θ).tsum_eq] at hadd
  unfold pairPosDiff
  linarith

theorem pairPosDiff_symm {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (θ φ : Θ) :
    pairPosDiff g θ φ = pairPosDiff g φ θ := by
  rw [pairPosDiff_eq_one_sub_min g hnn hsum θ φ,
    pairPosDiff_eq_one_sub_min g hnn hsum φ θ]
  simp_rw [min_comm]

theorem bddAbove_pairPosDiff {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) :
    BddAbove (Set.range (fun p : Θ × Θ => pairPosDiff g p.1 p.2)) :=
  ⟨1, by rintro _ ⟨p, rfl⟩; exact pairPosDiff_le_one g hnn hsum p.1 p.2⟩

theorem evalWord_sub_le_pairPosDiff {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1)
    (θ φ : Θ) (w : List Bool) :
    evalWord (g θ) w - evalWord (g φ) w ≤ pairPosDiff g θ φ := by
  unfold evalWord pairPosDiff
  rw [← Finset.sum_sub_distrib]
  have hstep : (∑ j ∈ Finset.range w.length,
      ((if Checkpoint.recentFirst w j then g θ j else 0) -
       (if Checkpoint.recentFirst w j then g φ j else 0))) ≤
      ∑ j ∈ Finset.range w.length, max (g θ j - g φ j) 0 := by
    refine Finset.sum_le_sum fun j _ => ?_
    cases Checkpoint.recentFirst w j <;> simp
  exact hstep.trans (Summable.sum_le_tsum (Finset.range w.length)
    (fun _ _ => le_max_right _ _) (summable_posDiff g hnn hsum θ φ))

private def posDiffWord (g f : ℕ → ℝ) (n : ℕ) : List Bool :=
  (List.ofFn fun j : Fin n => decide (f j ≤ g j)).reverse

private lemma posDiffWord_length (g f : ℕ → ℝ) (n : ℕ) :
    (posDiffWord g f n).length = n := by
  simp [posDiffWord]

private lemma evalWord_sub_posDiffWord (g f : ℕ → ℝ) (n : ℕ) :
    evalWord g (posDiffWord g f n) - evalWord f (posDiffWord g f n) =
      ∑ j ∈ Finset.range n, max (g j - f j) 0 := by
  unfold evalWord
  rw [posDiffWord_length, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hjn : j < n := Finset.mem_range.mp hj
  rw [posDiffWord, Checkpoint.recentFirst_ofFn_reverse _ hjn]
  by_cases h : f j ≤ g j
  · simp [h, max_eq_left (sub_nonneg.mpr h)]
  · simp [h, max_eq_right (sub_nonpos.mpr (le_of_not_ge h))]

/-- First identity of Eq. (eq:filter-overlap): the full-history worst-case output
diameter across all finite binary words equals `sup_{θ, φ} ∑_{j ≥ 0} (g_θ(j) - g_φ(j))_+`. -/
theorem full_history_overlap_diam {Θ : Type*} [Nonempty Θ] (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) :
    (⨆ w : List Bool, ⨆ p : Θ × Θ, evalWord (g p.1) w - evalWord (g p.2) w) =
      overlapDiam g := by
  have hbdd_pair := bddAbove_pairPosDiff g hnn hsum
  have hbdd_w (w : List Bool) :
      BddAbove (Set.range fun p : Θ × Θ => evalWord (g p.1) w - evalWord (g p.2) w) :=
    ⟨1, by
      rintro _ ⟨p, rfl⟩
      linarith [evalWord_le_one (hnn p.1) (hsum p.1) w, evalWord_nonneg (hnn p.2) w]⟩
  have hbdd_outer :
      BddAbove (Set.range fun w : List Bool => ⨆ p : Θ × Θ, evalWord (g p.1) w - evalWord (g p.2) w) :=
    ⟨1, by
      rintro _ ⟨w, rfl⟩
      exact ciSup_le fun p => by
        linarith [evalWord_le_one (hnn p.1) (hsum p.1) w, evalWord_nonneg (hnn p.2) w]⟩
  apply le_antisymm
  · exact ciSup_le fun w => ciSup_le fun p =>
      (evalWord_sub_le_pairPosDiff g hnn hsum p.1 p.2 w).trans (le_ciSup hbdd_pair p)
  · refine ciSup_le fun p => ?_
    have htend : Tendsto (fun n : ℕ => ∑ j ∈ Finset.range n, max (g p.1 j - g p.2 j) 0)
        atTop (𝓝 (pairPosDiff g p.1 p.2)) :=
      (summable_posDiff g hnn hsum p.1 p.2).hasSum.tendsto_sum_nat
    refine le_of_tendsto htend (Eventually.of_forall fun n => ?_)
    rw [← evalWord_sub_posDiffWord (g p.1) (g p.2) n]
    exact (le_ciSup (hbdd_w (posDiffWord (g p.1) (g p.2) n)) p).trans
      (le_ciSup hbdd_outer (posDiffWord (g p.1) (g p.2) n))

/-- Exact full-history minimax error floor for any normalized nonnegative filter family
(prior to any single-crossing assumption): uniform error `e` is achievable iff
`overlapDiam g / 2 ≤ e`. -/
theorem full_history_overlap_minimax {Θ : Type*} [Nonempty Θ] (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (e : ℝ) :
    (∃ decode : List Bool → ℝ, ∀ w θ, |evalWord (g θ) w - decode w| ≤ e) ↔
      overlapDiam g / 2 ≤ e := by
  have hbdd_pair := bddAbove_pairPosDiff g hnn hsum
  constructor
  · rintro ⟨dec, safe⟩
    have hle : overlapDiam g ≤ 2 * e := by
      refine ciSup_le fun p => ?_
      have htend : Tendsto (fun n : ℕ => ∑ j ∈ Finset.range n, max (g p.1 j - g p.2 j) 0)
          atTop (𝓝 (pairPosDiff g p.1 p.2)) :=
        (summable_posDiff g hnn hsum p.1 p.2).hasSum.tendsto_sum_nat
      refine le_of_tendsto htend (Eventually.of_forall fun n => ?_)
      let w := posDiffWord (g p.1) (g p.2) n
      have h1 := (abs_le.mp (safe w p.1)).2
      have h2 := (abs_le.mp (safe w p.2)).1
      rw [← evalWord_sub_posDiffWord (g p.1) (g p.2) n]
      linarith
    linarith
  · intro he
    let V (w : List Bool) : Set ℝ := Set.range fun θ : Θ => evalWord (g θ) w
    refine ⟨fun w => (sSup (V w) + sInf (V w)) / 2, fun w θ => ?_⟩
    have hne : (V w).Nonempty := ⟨evalWord (g θ) w, θ, rfl⟩
    have hbddU : BddAbove (V w) :=
      ⟨1, by rintro _ ⟨φ, rfl⟩; exact evalWord_le_one (hnn φ) (hsum φ) w⟩
    have hbddL : BddBelow (V w) :=
      ⟨0, by rintro _ ⟨φ, rfl⟩; exact evalWord_nonneg (hnn φ) w⟩
    have hmem : evalWord (g θ) w ∈ V w := ⟨θ, rfl⟩
    have hlo : sInf (V w) ≤ evalWord (g θ) w := csInf_le hbddL hmem
    have hhi : evalWord (g θ) w ≤ sSup (V w) := le_csSup hbddU hmem
    have hspread : sSup (V w) - sInf (V w) ≤ overlapDiam g := by
      have hle_inf : ∀ y ∈ V w, y ≤ sInf (V w) + overlapDiam g := by
        rintro _ ⟨θ₁, rfl⟩
        have hle_each : ∀ z ∈ V w, evalWord (g θ₁) w - overlapDiam g ≤ z := by
          rintro _ ⟨θ₂, rfl⟩
          have hdiff := (evalWord_sub_le_pairPosDiff g hnn hsum θ₁ θ₂ w).trans
            (le_ciSup hbdd_pair (θ₁, θ₂))
          change evalWord (g θ₁) w - evalWord (g θ₂) w ≤ overlapDiam g at hdiff
          linarith
        have hinf := le_csInf hne hle_each
        linarith
      have hsup := csSup_le hne hle_inf
      linarith
    exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem pairWindowGap_le_one {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (m : ℕ) (θ φ : Θ) :
    pairWindowGap g m θ φ ≤ 1 := by
  unfold pairWindowGap
  have hsum_nn : 0 ≤ ∑ j ∈ Finset.range m, min (g θ j) (g φ j) :=
    Finset.sum_nonneg fun j _ => le_min (hnn θ j) (hnn φ j)
  linarith

theorem bddAbove_pairWindowGap {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (m : ℕ) :
    BddAbove (Set.range fun p : Θ × Θ => pairWindowGap g m p.1 p.2) :=
  ⟨1, by rintro _ ⟨p, rfl⟩; exact pairWindowGap_le_one g hnn m p.1 p.2⟩

/-- Any two words sharing the same length-`m` sliding window differ across `(θ, φ)` by at
most `pairWindowGap g m θ φ = 1 - ∑_{j < m} min(g_θ(j), g_φ(j))`. -/
theorem evalWord_window_sub_le {Θ : Type*} (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1)
    {m : ℕ} {w₁ w₂ : List Bool} (hwin : Checkpoint.window m w₁ = Checkpoint.window m w₂)
    (θ φ : Θ) :
    evalWord (g θ) w₁ - evalWord (g φ) w₂ ≤ pairWindowGap g m θ φ := by
  let L₁ := max m w₁.length
  let L₂ := max m w₂.length
  have hsplit (L : ℕ) (hL : m ≤ L) :
      Finset.range L = Finset.range m ∪ Finset.Ico m L := by
    ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
  have hdisj (L : ℕ) : Disjoint (Finset.range m) (Finset.Ico m L) :=
    Finset.disjoint_left.mpr fun j hj1 hj2 => by
      simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
  have hagree {j : ℕ} (hj : j < m) :
      Checkpoint.recentFirst w₁ j = Checkpoint.recentFirst w₂ j := by
    have h := congrFun hwin j
    simpa [Checkpoint.window, hj] using h
  have hw₁_hi : evalWord (g θ) w₁ ≤
      (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₁ j then g θ j else 0) +
        (1 - ∑ j ∈ Finset.range m, g θ j) := by
    rw [evalWord_eq_range (g θ) w₁ (le_max_right m w₁.length),
      hsplit L₁ (le_max_left m w₁.length), Finset.sum_union (hdisj L₁)]
    have htail : (∑ j ∈ Finset.Ico m L₁, if Checkpoint.recentFirst w₁ j then g θ j else 0) ≤
        ∑ j ∈ Finset.Ico m L₁, g θ j :=
      Finset.sum_le_sum fun j _ => by split <;> [exact le_rfl; exact hnn θ j]
    have htot : (∑ j ∈ Finset.range m, g θ j) + (∑ j ∈ Finset.Ico m L₁, g θ j) ≤ 1 := by
      rw [← Finset.sum_union (hdisj L₁), ← hsplit L₁ (le_max_left m w₁.length)]
      exact sum_range_le_one (hnn θ) (hsum θ) L₁
    linarith
  have hw₂_lo : (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₁ j then g φ j else 0) ≤
      evalWord (g φ) w₂ := by
    rw [evalWord_eq_range (g φ) w₂ (le_max_right m w₂.length),
      hsplit L₂ (le_max_left m w₂.length), Finset.sum_union (hdisj L₂)]
    have hfront : (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₁ j then g φ j else 0) =
        ∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₂ j then g φ j else 0 :=
      Finset.sum_congr rfl fun j hj => by rw [hagree (Finset.mem_range.mp hj)]
    have htail_nn : 0 ≤ ∑ j ∈ Finset.Ico m L₂, if Checkpoint.recentFirst w₂ j then g φ j else 0 :=
      Finset.sum_nonneg fun j _ => by split <;> [exact hnn φ j; exact le_rfl]
    linarith
  have hoverlap :
      1 - (∑ j ∈ Finset.range m, g θ j) +
        (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₁ j then g θ j else 0) -
        (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₁ j then g φ j else 0) ≤
      pairWindowGap g m θ φ := by
    have hfin := (window_overlap (fun j : Fin m => g θ (j : ℕ)) (fun j : Fin m => g φ (j : ℕ))).2
      ⟨fun j : Fin m => Checkpoint.recentFirst w₁ (j : ℕ), rfl⟩
    simp only [part, pairWindowGap] at hfin ⊢
    rw [Fin.sum_univ_eq_sum_range (fun j => g θ j) m,
      Fin.sum_univ_eq_sum_range (fun j => if Checkpoint.recentFirst w₁ j then g θ j else 0) m,
      Fin.sum_univ_eq_sum_range (fun j => if Checkpoint.recentFirst w₁ j then g φ j else 0) m,
      Fin.sum_univ_eq_sum_range (fun j => min (g θ j) (g φ j)) m] at hfin
    exact hfin
  linarith

private lemma window_midpoint_safe {Θ : Type*} [Nonempty Θ] (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (m : ℕ) {e : ℝ}
    (he : windowOverlapDiam g m / 2 ≤ e) :
    ∃ dec : (ℕ → Bool) → ℝ,
      ∀ w θ, |evalWord (g θ) w - dec (Checkpoint.window m w)| ≤ e := by
  have hbdd_gap := bddAbove_pairWindowGap g hnn m
  let W (u : ℕ → Bool) : Set ℝ :=
    {y : ℝ | ∃ w θ, Checkpoint.window m w = u ∧ y = evalWord (g θ) w}
  refine ⟨fun u => (sSup (W u) + sInf (W u)) / 2, fun w θ => ?_⟩
  let u := Checkpoint.window m w
  have hmem : evalWord (g θ) w ∈ W u := ⟨w, θ, rfl, rfl⟩
  have hne : (W u).Nonempty := ⟨evalWord (g θ) w, hmem⟩
  have hbddU : BddAbove (W u) := ⟨1, by
    rintro _ ⟨w', φ, _, rfl⟩; exact evalWord_le_one (hnn φ) (hsum φ) w'⟩
  have hbddL : BddBelow (W u) := ⟨0, by
    rintro _ ⟨w', φ, _, rfl⟩; exact evalWord_nonneg (hnn φ) w'⟩
  have hlo : sInf (W u) ≤ evalWord (g θ) w := csInf_le hbddL hmem
  have hhi : evalWord (g θ) w ≤ sSup (W u) := le_csSup hbddU hmem
  have hspread : sSup (W u) - sInf (W u) ≤ windowOverlapDiam g m := by
    have hle_inf : ∀ y ∈ W u, y ≤ sInf (W u) + windowOverlapDiam g m := by
      rintro _ ⟨w₁, θ₁, hw₁, rfl⟩
      have hle_each : ∀ z ∈ W u, evalWord (g θ₁) w₁ - windowOverlapDiam g m ≤ z := by
        rintro _ ⟨w₂, θ₂, hw₂, rfl⟩
        have hdiff := (evalWord_window_sub_le g hnn hsum (hw₁.trans hw₂.symm) θ₁ θ₂).trans
          (le_ciSup hbdd_gap (θ₁, θ₂))
        change evalWord (g θ₁) w₁ - evalWord (g θ₂) w₂ ≤ windowOverlapDiam g m at hdiff
        linarith
      have hinf := le_csInf hne hle_each
      linarith
    have hsup := csSup_le hne hle_inf
    linarith
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Second identity of Eq. (eq:filter-overlap): exact minimax error for timed
length-`m` sliding-window decoders over any normalized nonnegative filter family
(prior to any single-crossing assumption). -/
theorem sliding_window_overlap_minimax {Θ : Type*} [Nonempty Θ] (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (m : ℕ) (e : ℝ) :
    (∃ dec : ℕ → (ℕ → Bool) → ℝ,
      ∀ w θ, |evalWord (g θ) w - dec w.length (Checkpoint.window m w)| ≤ e) ↔
    windowOverlapDiam g m / 2 ≤ e := by
  constructor
  · rintro ⟨dec, safe⟩
    have hle : windowOverlapDiam g m ≤ 2 * e := by
      refine ciSup_le fun p => ?_
      let θ := p.1
      let φ := p.2
      let base := posDiffWord (g θ) (g φ) m
      have hbase_len : base.length = m := posDiffWord_length (g θ) (g φ) m
      have hstep (N : ℕ) :
          (∑ j ∈ Finset.range (N + m), g θ j) -
            (∑ j ∈ Finset.range m, min (g θ j) (g φ j)) ≤ 2 * e := by
        let w₁ := List.replicate N true ++ base
        let w₂ := List.replicate N false ++ base
        have hlen1 : w₁.length = N + m := by simp [w₁, hbase_len]
        have hlen2 : w₂.length = N + m := by simp [w₂, hbase_len]
        have hwin : Checkpoint.window m w₁ = Checkpoint.window m w₂ := by
          rw [Checkpoint.window_append m _ base hbase_len.ge,
            Checkpoint.window_append m _ base hbase_len.ge]
        have hsplit : Finset.range (N + m) = Finset.range m ∪ Finset.Ico m (N + m) := by
          ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
        have hdisj : Disjoint (Finset.range m) (Finset.Ico m (N + m)) :=
          Finset.disjoint_left.mpr fun j hj1 hj2 => by
            simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
        have hw₁_eq : evalWord (g θ) w₁ =
            evalWord (g θ) base + ∑ j ∈ Finset.Ico m (N + m), g θ j := by
          rw [evalWord_eq_range (g θ) w₁ hlen1.le, hsplit, Finset.sum_union hdisj]
          have hf : (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₁ j then g θ j else 0) =
              evalWord (g θ) base := by
            unfold evalWord; rw [hbase_len]
            refine Finset.sum_congr rfl fun j hj => ?_
            rw [Checkpoint.recentFirst_append_lt _ _ (by rw [hbase_len]; exact Finset.mem_range.mp hj)]
          have ht : (∑ j ∈ Finset.Ico m (N + m), if Checkpoint.recentFirst w₁ j then g θ j else 0) =
              ∑ j ∈ Finset.Ico m (N + m), g θ j := by
            refine Finset.sum_congr rfl fun j hj => ?_
            have hj1 := (Finset.mem_Ico.mp hj).1
            have hj2 := (Finset.mem_Ico.mp hj).2
            rw [Checkpoint.recentFirst_append_ge _ _ (by rw [hbase_len]; exact hj1),
              hbase_len, Checkpoint.recentFirst_replicate_lt N true (by omega)]
            simp
          rw [hf, ht]
        have hw₂_eq : evalWord (g φ) w₂ = evalWord (g φ) base := by
          rw [evalWord_eq_range (g φ) w₂ hlen2.le, hsplit, Finset.sum_union hdisj]
          have hf : (∑ j ∈ Finset.range m, if Checkpoint.recentFirst w₂ j then g φ j else 0) =
              evalWord (g φ) base := by
            unfold evalWord; rw [hbase_len]
            refine Finset.sum_congr rfl fun j hj => ?_
            rw [Checkpoint.recentFirst_append_lt _ _ (by rw [hbase_len]; exact Finset.mem_range.mp hj)]
          have ht : (∑ j ∈ Finset.Ico m (N + m), if Checkpoint.recentFirst w₂ j then g φ j else 0) = 0 := by
            refine Finset.sum_eq_zero fun j hj => ?_
            have hj1 := (Finset.mem_Ico.mp hj).1
            rw [Checkpoint.recentFirst_append_ge _ _ (by rw [hbase_len]; exact hj1),
              Checkpoint.recentFirst_replicate_false]
            simp
          rw [hf, ht, add_zero]
        have hdiff_id :
            evalWord (g θ) w₁ - evalWord (g φ) w₂ =
            (∑ j ∈ Finset.range (N + m), g θ j) -
              (∑ j ∈ Finset.range m, min (g θ j) (g φ j)) := by
          rw [hw₁_eq, hw₂_eq, hsplit, Finset.sum_union hdisj]
          have hbase_diff := evalWord_sub_posDiffWord (g θ) (g φ) m
          have hsum_m : (∑ j ∈ Finset.range m, max (g θ j - g φ j) 0) +
              (∑ j ∈ Finset.range m, min (g θ j) (g φ j)) = ∑ j ∈ Finset.range m, g θ j := by
            rw [← Finset.sum_add_distrib]
            exact Finset.sum_congr rfl fun j _ => max_sub_add_min (g θ j) (g φ j)
          change evalWord (g θ) base - evalWord (g φ) base = _ at hbase_diff
          linarith
        have h1 := (abs_le.mp (safe w₁ θ)).2
        have h2 := (abs_le.mp (safe w₂ φ)).1
        rw [hlen1] at h1
        rw [hlen2, ← hwin] at h2
        linarith
      have htend : Tendsto (fun N : ℕ =>
          (∑ j ∈ Finset.range (N + m), g θ j) - ∑ j ∈ Finset.range m, min (g θ j) (g φ j))
          atTop (𝓝 (1 - ∑ j ∈ Finset.range m, min (g θ j) (g φ j))) :=
        ((hsum θ).tendsto_sum_nat.comp (tendsto_add_atTop_nat m)).sub_const _
      exact le_of_tendsto htend (Eventually.of_forall hstep)
    linarith
  · intro he
    obtain ⟨dec, hdec⟩ := window_midpoint_safe g hnn hsum m he
    exact ⟨fun _ => dec, hdec⟩

/-- Untimed sliding-window decoders achieve the exact same overlap minimax error as timed ones. -/
theorem sliding_window_overlap_minimax_untimed {Θ : Type*} [Nonempty Θ] (g : Θ → ℕ → ℝ)
    (hnn : ∀ θ j, 0 ≤ g θ j) (hsum : ∀ θ, HasSum (g θ) 1) (m : ℕ) (e : ℝ) :
    (∃ dec : (ℕ → Bool) → ℝ,
      ∀ w θ, |evalWord (g θ) w - dec (Checkpoint.window m w)| ≤ e) ↔
    windowOverlapDiam g m / 2 ≤ e := by
  constructor
  · rintro ⟨dec, safe⟩
    exact (sliding_window_overlap_minimax g hnn hsum m e).mp ⟨fun _ => dec, safe⟩
  · exact window_midpoint_safe g hnn hsum m

end
end NormalizedOverlap

#print axioms window_minimax
#print axioms window_overlap
#print axioms full_history_overlap_diam
#print axioms full_history_overlap_minimax
#print axioms sliding_window_overlap_minimax
#print axioms sliding_window_overlap_minimax_untimed
end FilterDiameter
