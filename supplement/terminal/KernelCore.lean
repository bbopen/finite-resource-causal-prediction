import CausalCore
import AgeLadder
import FilterDiameter
import LayerCollision
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# Family-independent monotone single-crossing filter theory

Core general-filter theory with zero dependency on concrete filter instances
(`RCFull` or `PowerLawFilter`):
1. Abstract compressed history emergence (`FutureCompat`, `incompat_clique_lower`,
   `autonomous_history_compression_iff`, delegated to `CausalCore.Checkpoint`).
2. `KernelFamily`: normalized monotone single-crossing filters with universal
   intrinsic error floor, exact sliding-window minimax identity, autonomous orbit
   pumping lower bound (`orbit_pump_le`, `autonomous_pumping_lower`), ROBP
   forced-band payment-to-tail lower bound (`universal_forced_band_lower`,
   `subcritical_payRatio_lower`), and universal sparse-event periodic/clocked
   upper bounds (`universal_sparse_event_upper`, `supercritical_geometric_upper`).
-/

namespace GeneralKernel
noncomputable section
open Classical Real Filter Topology Set Checkpoint

/-! ## Part A: Emergence of compressed causal history (delegated to `CausalCore.Checkpoint`) -/

/-- Two finite histories `v` and `w` are future-compatible under specification `ok` if
every common continuation `x` admits at least one output acceptable for both. -/
abbrev FutureCompat {U Y : Type} (ok : List U → Y → Prop) (v w : List U) : Prop :=
  Checkpoint.FutureCompat ok v w

/-- Any finite collection of clock-aligned pairwise future-incompatible histories forces
at least as many checkpoint states as histories. -/
theorem incompat_clique_lower {C U Y : Type} {K m : ℕ}
    (A : Machine C (Fin K) U Y) (clock : ℕ → C) (ok : List U → Y → Prop)
    (safe : ∀ w, ok w (output A clock w))
    (t₀ : ℕ) (words : Fin m → List U)
    (hshift : ∀ i s, clock ((words i).length + s) = clock (t₀ + s))
    (hincompat : ∀ i j, i ≠ j → ¬ FutureCompat ok (words i) (words j)) :
    m ≤ K :=
  Checkpoint.incompat_clique_lower A clock ok safe t₀ words hshift hincompat

/-- Autonomous specialization: arbitrary-length future-incompatible histories force `m ≤ K`. -/
theorem autonomous_incompat_clique_lower {U Y : Type} {K m : ℕ}
    (A : Autonomous (Fin K) U Y) (ok : List U → Y → Prop)
    (safe : ∀ w, ok w (output A (fun _ => ()) w)) (words : Fin m → List U)
    (hincompat : ∀ i j, i ≠ j → ¬ FutureCompat ok (words i) (words j)) :
    m ≤ K :=
  Checkpoint.autonomous_incompat_clique_lower A ok safe words hincompat

/-- Equal-length clocked specialization: `m ≤ K`. -/
theorem clocked_equal_len_incompat_lower {U Y : Type} {K m : ℕ}
    (A : Clocked (Fin K) U Y) (ok : List U → Y → Prop)
    (safe : ∀ w, ok w (output A id w)) (T : ℕ) (words : Fin m → List U)
    (hlen : ∀ i, (words i).length = T)
    (hincompat : ∀ i j, i ≠ j → ¬ FutureCompat ok (words i) (words j)) :
    m ≤ K :=
  Checkpoint.clocked_equal_len_incompat_lower A ok safe T words hlen hincompat

/-- Characterization of emergent compressed history for autonomous finite-state observers:
an autonomous `K`-state predictor exists iff histories admit a transition-closed `K`-class
partition into jointly output-compatible equivalence classes. -/
theorem autonomous_history_compression_iff {U Y : Type} (ok : List U → Y → Prop) (K : ℕ) :
    (∃ A : Autonomous (Fin K) U Y, ∀ w, ok w (output A (fun _ => ()) w)) ↔
    ∃ P : List U → Fin K,
      (∀ v w u, P v = P w → P (v ++ [u]) = P (w ++ [u])) ∧
      (∀ q : Fin K, ∃ y : Y, ∀ w, P w = q → ok w y) :=
  Checkpoint.autonomous_history_compression_iff ok K

/-! ## Part B: General monotone single-crossing kernels and the R(p) phase transition -/

structure KernelFamily (a b : ℝ) where
  k : ℕ
  hk : 1 ≤ k
  hab : a < b
  S : ℝ → ℕ → ℝ
  S_zero : ∀ θ ∈ Icc a b, S θ 0 = 1
  S_antitone_age : ∀ θ ∈ Icc a b, Antitone (S θ)
  S_nonneg : ∀ θ ∈ Icc a b, ∀ j, 0 ≤ S θ j
  S_tendsto : ∀ θ ∈ Icc a b, Tendsto (S θ) atTop (𝓝 0)
  below_cross : ∀ j < k, ∀ θ ∈ Icc a b,
    (S a j - S a (j + 1)) ≤ (S θ j - S θ (j + 1)) ∧ (S θ j - S θ (j + 1)) ≤ (S b j - S b (j + 1))
  above_cross : ∀ j, k ≤ j → ∀ θ ∈ Icc a b,
    (S b j - S b (j + 1)) ≤ (S θ j - S θ (j + 1)) ∧ (S θ j - S θ (j + 1)) ≤ (S a j - S a (j + 1))
  weight_antitone_a : ∀ i j, k ≤ i → i ≤ j → (S a j - S a (j + 1)) ≤ (S a i - S a (i + 1))
  weight_antitone_b : ∀ i j, k ≤ i → i ≤ j → (S b j - S b (j + 1)) ≤ (S b i - S b (i + 1))

namespace KernelFamily
variable {a b : ℝ} (K : KernelFamily a b)

def weight (θ : ℝ) (j : ℕ) : ℝ := K.S θ j - K.S θ (j + 1)

def eval (θ : ℝ) (w : List Bool) : ℝ :=
  ∑ j ∈ Finset.range w.length, if Checkpoint.recentFirst w j then K.weight θ j else 0

def diam : ℝ := K.S a K.k - K.S b K.k

def Accurate (δ : ℝ) (w : List Bool) (y : ℝ) : Prop :=
  ∀ θ ∈ Icc a b, |K.eval θ w - y| ≤ K.diam / 2 + δ

/-- Payment-to-tail ratio balancing single slow-endpoint tap against fast-endpoint tail. -/
def payRatio (p : ℕ) : ℝ := K.weight a p / K.S b p

theorem weight_nonneg {θ : ℝ} (hθ : θ ∈ Icc a b) (j : ℕ) : 0 ≤ K.weight θ j :=
  sub_nonneg.mpr (K.S_antitone_age θ hθ (Nat.le_succ j))

theorem sum_weight (θ : ℝ) : ∀ m : ℕ, ∑ j ∈ Finset.range m, K.weight θ j = K.S θ 0 - K.S θ m
  | 0 => by simp
  | m + 1 => by
    rw [Finset.sum_range_succ, sum_weight θ m]
    unfold weight
    ring

theorem sum_weight_ico (θ : ℝ) {m n : ℕ} (hmn : m ≤ n) :
    ∑ j ∈ Finset.Ico m n, K.weight θ j = K.S θ m - K.S θ n := by
  have hdisj : Disjoint (Finset.range m) (Finset.Ico m n) :=
    Finset.disjoint_left.mpr fun j hj1 hj2 => by
      simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
  have hunion : Finset.range n = Finset.range m ∪ Finset.Ico m n := by
    ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
  have hsum : (∑ j ∈ Finset.range n, K.weight θ j) =
      (∑ j ∈ Finset.range m, K.weight θ j) + ∑ j ∈ Finset.Ico m n, K.weight θ j := by
    rw [hunion, Finset.sum_union hdisj]
  rw [sum_weight K θ n, sum_weight K θ m] at hsum
  linarith

theorem S_below_k {θ : ℝ} (hθ : θ ∈ Icc a b) {j : ℕ} (hj : j ≤ K.k) :
    K.S b j ≤ K.S θ j ∧ K.S θ j ≤ K.S a j := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  have hsum :
      ∑ i ∈ Finset.range j, K.weight a i ≤ ∑ i ∈ Finset.range j, K.weight θ i ∧
      ∑ i ∈ Finset.range j, K.weight θ i ≤ ∑ i ∈ Finset.range j, K.weight b i :=
    ⟨Finset.sum_le_sum fun i hi => (K.below_cross i (by simp only [Finset.mem_range] at hi; omega) θ hθ).1,
     Finset.sum_le_sum fun i hi => (K.below_cross i (by simp only [Finset.mem_range] at hi; omega) θ hθ).2⟩
  rw [sum_weight, sum_weight, sum_weight, K.S_zero a ha, K.S_zero θ hθ, K.S_zero b hb] at hsum
  exact ⟨by linarith, by linarith⟩

theorem S_above_k {θ : ℝ} (hθ : θ ∈ Icc a b) {m : ℕ} (hm : K.k ≤ m) :
    K.S b m ≤ K.S θ m ∧ K.S θ m ≤ K.S a m := by
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hstep1 : ∀ N ≥ m, K.S b m - K.S b N ≤ K.S θ m - K.S θ N := by
    intro N hN
    rw [← sum_weight_ico K b hN, ← sum_weight_ico K θ hN]
    exact Finset.sum_le_sum fun j hj =>
      (K.above_cross j (by simp only [Finset.mem_Ico] at hj; omega) θ hθ).1
  have hstep2 : ∀ N ≥ m, K.S θ m - K.S θ N ≤ K.S a m - K.S a N := by
    intro N hN
    rw [← sum_weight_ico K θ hN, ← sum_weight_ico K a hN]
    exact Finset.sum_le_sum fun j hj =>
      (K.above_cross j (by simp only [Finset.mem_Ico] at hj; omega) θ hθ).2
  have ht_b : Tendsto (fun N => K.S b m - K.S b N) atTop (𝓝 (K.S b m - 0)) :=
    tendsto_const_nhds.sub (K.S_tendsto b hb)
  have ht_θ : Tendsto (fun N => K.S θ m - K.S θ N) atTop (𝓝 (K.S θ m - 0)) :=
    tendsto_const_nhds.sub (K.S_tendsto θ hθ)
  have ht_a : Tendsto (fun N => K.S a m - K.S a N) atTop (𝓝 (K.S a m - 0)) :=
    tendsto_const_nhds.sub (K.S_tendsto a ha)
  have h1 : K.S b m ≤ K.S θ m := by
    have hev : ∀ᶠ N in atTop, K.S b m - K.S b N ≤ K.S θ m - K.S θ N :=
      eventually_atTop.mpr ⟨m, hstep1⟩
    simpa only [sub_zero] using le_of_tendsto_of_tendsto ht_b ht_θ hev
  have h2 : K.S θ m ≤ K.S a m := by
    have hev : ∀ᶠ N in atTop, K.S θ m - K.S θ N ≤ K.S a m - K.S a N :=
      eventually_atTop.mpr ⟨m, hstep2⟩
    simpa only [sub_zero] using le_of_tendsto_of_tendsto ht_θ ht_a hev
  exact ⟨h1, h2⟩

theorem diam_nonneg : 0 ≤ K.diam := by
  unfold diam
  have h := S_below_k K (⟨le_rfl, K.hab.le⟩ : a ∈ Icc a b) le_rfl
  linarith [h.1]

def commonWeight (j : ℕ) : ℝ :=
  if j < K.k then K.weight a j else K.weight b j

theorem commonWeight_le {θ : ℝ} (hθ : θ ∈ Icc a b) (j : ℕ) :
    K.commonWeight j ≤ K.weight θ j := by
  unfold commonWeight
  split
  next h => exact (K.below_cross j h θ hθ).1
  next h => exact (K.above_cross j (by omega) θ hθ).1

theorem sum_commonWeight {m : ℕ} (hm : K.k ≤ m) :
    ∑ j ∈ Finset.range m, K.commonWeight j = 1 - K.diam - K.S b m := by
  have hunion : Finset.range m = Finset.range K.k ∪ Finset.Ico K.k m := by
    ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
  have hdisj : Disjoint (Finset.range K.k) (Finset.Ico K.k m) :=
    Finset.disjoint_left.mpr fun j hj1 hj2 => by
      simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
  rw [hunion, Finset.sum_union hdisj]
  have h1 : ∑ j ∈ Finset.range K.k, K.commonWeight j = 1 - K.S a K.k := by
    calc
      ∑ j ∈ Finset.range K.k, K.commonWeight j
          = ∑ j ∈ Finset.range K.k, K.weight a j :=
            Finset.sum_congr rfl fun j hj => by simp [commonWeight, Finset.mem_range.mp hj]
      _ = K.S a 0 - K.S a K.k := sum_weight K a K.k
      _ = 1 - K.S a K.k := by rw [K.S_zero a ⟨le_rfl, K.hab.le⟩]
  have h2 : ∑ j ∈ Finset.Ico K.k m, K.commonWeight j = K.S b K.k - K.S b m := by
    calc
      ∑ j ∈ Finset.Ico K.k m, K.commonWeight j
          = ∑ j ∈ Finset.Ico K.k m, K.weight b j :=
            Finset.sum_congr rfl fun j hj => by
              have hjk := (Finset.mem_Ico.mp hj).1
              simp [commonWeight, show ¬ j < K.k by omega]
      _ = K.S b K.k - K.S b m := sum_weight_ico K b hm
  rw [h1, h2]
  unfold diam
  ring

private theorem eval_eq_range (θ : ℝ) (w : List Bool) {L : ℕ} (hL : w.length ≤ L) :
    K.eval θ w = ∑ j ∈ Finset.range L, if Checkpoint.recentFirst w j then K.weight θ j else 0 :=
  FilterDiameter.evalWord_eq_range (K.weight θ) w hL

theorem hasSum_weight {θ : ℝ} (hθ : θ ∈ Icc a b) : HasSum (K.weight θ) 1 := by
  rw [hasSum_iff_tendsto_nat_of_nonneg (K.weight_nonneg hθ)]
  have hfn : (fun n : ℕ => ∑ j ∈ Finset.range n, K.weight θ j) = fun n => 1 - K.S θ n := by
    funext n; rw [K.sum_weight θ n, K.S_zero θ hθ]
  rw [hfn]
  simpa using tendsto_const_nhds.sub (K.S_tendsto θ hθ)

theorem commonWeight_nonneg (j : ℕ) : 0 ≤ K.commonWeight j := by
  unfold commonWeight
  split
  · exact K.weight_nonneg ⟨le_rfl, K.hab.le⟩ j
  · exact K.weight_nonneg ⟨K.hab.le, le_rfl⟩ j

theorem commonWeight_eq_min_endpoints (j : ℕ) :
    min (K.weight b j) (K.weight a j) = K.commonWeight j := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  unfold commonWeight
  split
  next h => exact min_eq_right (K.below_cross j h b hb).1
  next h => exact min_eq_left (K.above_cross j (by omega) a ha).1

theorem hasSum_commonWeight : HasSum K.commonWeight (1 - K.diam) := by
  rw [hasSum_iff_tendsto_nat_of_nonneg K.commonWeight_nonneg]
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  have htend : Tendsto (fun m : ℕ => 1 - K.diam - K.S b m) atTop (𝓝 (1 - K.diam)) := by
    simpa using (tendsto_const_nhds (x := 1 - K.diam)).sub (K.S_tendsto b hb)
  refine htend.congr' ?_
  filter_upwards [eventually_ge_atTop K.k] with m hm
  exact (K.sum_commonWeight hm).symm

/-- Single-crossing collapses the general overlap diameter to `K.diam = S_a(k) - S_b(k)`. -/
theorem overlapDiam_eq :
    FilterDiameter.overlapDiam (fun θ : Icc a b => K.weight θ.1) = K.diam := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  haveI : Nonempty (Icc a b) := ⟨⟨a, ha⟩⟩
  have hnn (θ : Icc a b) (j : ℕ) : 0 ≤ K.weight θ.1 j := K.weight_nonneg θ.2 j
  have hsum (θ : Icc a b) : HasSum (K.weight θ.1) 1 := K.hasSum_weight θ.2
  have hbdd := FilterDiameter.bddAbove_pairPosDiff (fun θ : Icc a b => K.weight θ.1) hnn hsum
  apply le_antisymm
  · refine ciSup_le fun p => ?_
    rw [FilterDiameter.pairPosDiff_eq_one_sub_min _ hnn hsum p.1 p.2]
    have hle : 1 - K.diam ≤ ∑' j : ℕ, min (K.weight p.1.1 j) (K.weight p.2.1 j) := by
      rw [← K.hasSum_commonWeight.tsum_eq]
      exact K.hasSum_commonWeight.summable.tsum_le_tsum
        (fun j => le_min (K.commonWeight_le p.1.2 j) (K.commonWeight_le p.2.2 j))
        (FilterDiameter.summable_min _ hnn hsum p.1 p.2)
    linarith
  · have hpair : FilterDiameter.pairPosDiff (fun θ : Icc a b => K.weight θ.1) ⟨b, hb⟩ ⟨a, ha⟩ = K.diam := by
      rw [FilterDiameter.pairPosDiff_eq_one_sub_min _ hnn hsum ⟨b, hb⟩ ⟨a, ha⟩]
      simp_rw [K.commonWeight_eq_min_endpoints]
      rw [K.hasSum_commonWeight.tsum_eq]
      ring
    exact hpair ▸ le_ciSup hbdd (⟨b, hb⟩, ⟨a, ha⟩)

/-- Single-crossing collapses the length-`m` sliding-window overlap diameter (`m ≥ k`) to
`K.diam + K.S b m`. -/
theorem windowOverlapDiam_eq {m : ℕ} (hm : K.k ≤ m) :
    FilterDiameter.windowOverlapDiam (fun θ : Icc a b => K.weight θ.1) m = K.diam + K.S b m := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  haveI : Nonempty (Icc a b) := ⟨⟨a, ha⟩⟩
  have hnn (θ : Icc a b) (j : ℕ) : 0 ≤ K.weight θ.1 j := K.weight_nonneg θ.2 j
  have hbdd := FilterDiameter.bddAbove_pairWindowGap (fun θ : Icc a b => K.weight θ.1) hnn m
  apply le_antisymm
  · refine ciSup_le fun p => ?_
    unfold FilterDiameter.pairWindowGap
    have hle : ∑ j ∈ Finset.range m, K.commonWeight j ≤
        ∑ j ∈ Finset.range m, min (K.weight p.1.1 j) (K.weight p.2.1 j) :=
      Finset.sum_le_sum fun j _ => le_min (K.commonWeight_le p.1.2 j) (K.commonWeight_le p.2.2 j)
    rw [K.sum_commonWeight hm] at hle
    linarith
  · have hpair : FilterDiameter.pairWindowGap (fun θ : Icc a b => K.weight θ.1) m ⟨b, hb⟩ ⟨a, ha⟩ =
        K.diam + K.S b m := by
      unfold FilterDiameter.pairWindowGap
      simp_rw [K.commonWeight_eq_min_endpoints]
      rw [K.sum_commonWeight hm]
      ring
    exact hpair ▸ le_ciSup hbdd (⟨b, hb⟩, ⟨a, ha⟩)

theorem replicate_true_eval (θ : ℝ) (n : ℕ) :
    K.eval θ (List.replicate n true) = K.S θ 0 - K.S θ n := by
  unfold eval
  rw [List.length_replicate]
  have hpt (j : ℕ) (hj : j ∈ Finset.range n) :
      (if Checkpoint.recentFirst (List.replicate n true) j then K.weight θ j else 0) = K.weight θ j := by
    rw [Checkpoint.recentFirst_replicate_lt n true (Finset.mem_range.mp hj)]; simp
  rw [Finset.sum_congr rfl hpt, sum_weight]

theorem eval_zero_pad (θ : ℝ) (N : ℕ) (w : List Bool) :
    K.eval θ (List.replicate N false ++ w) = K.eval θ w := by
  unfold eval
  rw [List.length_append, List.length_replicate, add_comm N w.length, Finset.sum_range_add]
  have hzero : (∑ j ∈ Finset.range N,
      if Checkpoint.recentFirst (List.replicate N false ++ w) (w.length + j) then K.weight θ (w.length + j) else 0) = 0 := by
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [Checkpoint.recentFirst_append_ge _ _ (Nat.le_add_right w.length j),
      Checkpoint.recentFirst_replicate_false]
    simp
  have hfront : (∑ j ∈ Finset.range w.length,
      if Checkpoint.recentFirst (List.replicate N false ++ w) j then K.weight θ j else 0) =
      ∑ j ∈ Finset.range w.length, if Checkpoint.recentFirst w j then K.weight θ j else 0 := by
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [Checkpoint.recentFirst_append_lt _ _ (Finset.mem_range.mp hj)]
  rw [hfront, hzero, add_zero]

/-- Universal intrinsic error floor `K.diam / 2` for every monotone single-crossing kernel,
derived directly from `FilterDiameter.full_history_overlap_minimax` via `overlapDiam_eq`. -/
theorem intrinsic_floor (e : ℝ) :
    (∃ decode : List Bool → ℝ, ∀ w, ∀ θ ∈ Icc a b, |K.eval θ w - decode w| ≤ e) ↔
    K.diam / 2 ≤ e := by
  haveI : Nonempty (Icc a b) := ⟨⟨a, le_rfl, K.hab.le⟩⟩
  have h := FilterDiameter.full_history_overlap_minimax (fun θ : Icc a b => K.weight θ.1)
    (fun θ j => K.weight_nonneg θ.2 j) (fun θ => K.hasSum_weight θ.2) e
  rw [K.overlapDiam_eq] at h
  rw [← h]
  constructor
  · rintro ⟨dec, ok⟩; exact ⟨dec, fun w θ => ok w θ.1 θ.2⟩
  · rintro ⟨dec, ok⟩; exact ⟨dec, fun w θ hθ => ok w ⟨θ, hθ⟩⟩

def WindowAccurate (δ : ℝ) (m : ℕ) : Prop :=
  ∃ dec : ℕ → (ℕ → Bool) → ℝ, ∀ w,
    K.Accurate δ w (dec w.length (Checkpoint.window m w))

/-- Exact sliding-window minimax identity for all `m ≥ K.k`: a width-`m` window achieves
excess error `δ` iff `K.S b m ≤ 2 * δ`, derived directly from
`FilterDiameter.sliding_window_overlap_minimax` via `windowOverlapDiam_eq`. -/
theorem sliding_window_exact {m : ℕ} (hm : K.k ≤ m) (δ : ℝ) :
    K.WindowAccurate δ m ↔ K.S b m ≤ 2 * δ := by
  haveI : Nonempty (Icc a b) := ⟨⟨a, le_rfl, K.hab.le⟩⟩
  have h := FilterDiameter.sliding_window_overlap_minimax (fun θ : Icc a b => K.weight θ.1)
    (fun θ j => K.weight_nonneg θ.2 j) (fun θ => K.hasSum_weight θ.2) m (K.diam / 2 + δ)
  rw [K.windowOverlapDiam_eq hm] at h
  have hiff : K.WindowAccurate δ m ↔ (K.diam + K.S b m) / 2 ≤ K.diam / 2 + δ := by
    rw [← h]
    constructor
    · rintro ⟨dec, ok⟩; exact ⟨dec, fun w θ => ok w θ.1 θ.2⟩
    · rintro ⟨dec, ok⟩; exact ⟨dec, fun w θ hθ => ok w ⟨θ, hθ⟩⟩
  rw [hiff]
  constructor <;> intro hle <;> linarith

/-- Autonomous orbit-pumping lemma: if an autonomous state orbit `q (n + 1) = next (q n)`
revisits a state (`q i = q j` with `i < j`) and a readout `obs (q n)` stays within
`(S_slow k - S_fast k) / 2 + δ` of both `S_fast k - S_fast (n + k)` and
`S_slow k - S_slow (n + k)` where `S_slow → 0`, then `S_fast (i + k) ≤ 2 * δ`. -/
theorem orbit_pump_le {S : Type*} (next : S → S) (q : ℕ → S)
    (hstep : ∀ n, q (n + 1) = next (q n)) (obs : S → ℝ)
    {S_fast S_slow : ℕ → ℝ} (htend : Tendsto S_slow atTop (𝓝 0))
    {k : ℕ} {δ : ℝ}
    (hfast : ∀ n, |(S_fast k - S_fast (n + k)) - obs (q n)| ≤ (S_slow k - S_fast k) / 2 + δ)
    (hslow : ∀ n, |(S_slow k - S_slow (n + k)) - obs (q n)| ≤ (S_slow k - S_fast k) / 2 + δ)
    {i j : ℕ} (hlt : i < j) (heq : q i = q j) :
    S_fast (i + k) ≤ 2 * δ := by
  let d := j - i
  have hd : 0 < d := Nat.sub_pos_of_lt hlt
  have hshift (m : ℕ) : q (i + m) = q (j + m) := by
    induction m with
    | zero => exact heq
    | succ m ih => simp only [Nat.add_succ, hstep, ih]
  have hloop (m : ℕ) : q (i + m * d) = q i := by
    induction m with
    | zero => simp
    | succ m ih =>
      have e : i + (m + 1) * d = j + m * d := by dsimp [d]; rw [Nat.succ_mul]; omega
      rw [e, ← hshift (m * d), ih]
  by_contra! hbad
  have hpos : 0 < S_fast (i + k) - 2 * δ := sub_pos.mpr hbad
  obtain ⟨N, hN⟩ := eventually_atTop.mp (htend.eventually_lt_const hpos)
  let m := N + 1
  have hlo := (abs_le.mp (hfast i)).1
  have hhi := (abs_le.mp (hslow (i + m * d))).2
  rw [hloop m] at hhi
  have hge : N ≤ i + m * d + k := by
    have hmd : N + 1 ≤ (N + 1) * d := Nat.le_mul_of_pos_right (N + 1) hd
    dsimp only [m]; omega
  have hsmall := hN (i + m * d + k) hge
  linarith

/-- Universal autonomous pumping lower bound: any autonomous `Fin K_st` predictor
accurate at `δ` satisfies `K.S b (K.k + K_st) ≤ 2 * δ`. -/
theorem autonomous_pumping_lower {δ : ℝ} {K_st : ℕ}
    (A : Autonomous (Fin K_st) Bool ℝ)
    (safe : ∀ w, K.Accurate δ w (output A (fun _ => ()) w)) :
    K.S b (K.k + K_st) ≤ 2 * δ := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  let q (n : ℕ) := run A (fun _ => ()) 0 A.start (List.replicate n true)
  let obs (s : Fin K_st) := A.read () (run A (fun _ => ()) 0 s (List.replicate K.k false))
  have step (n : ℕ) : q (n + 1) = A.step () (q n) true := by
    simp [q, List.replicate_succ', Checkpoint.run_append, run]
  have hval (θ : ℝ) (n : ℕ) :
      K.eval θ (List.replicate n true ++ List.replicate K.k false) = K.S θ K.k - K.S θ (n + K.k) := by
    have hlen : (List.replicate n true ++ List.replicate K.k false).length = n + K.k := by simp
    rw [eval_eq_range K θ _ hlen.le]
    have hu : Finset.range (n + K.k) = Finset.range K.k ∪ Finset.Ico K.k (n + K.k) := by
      ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
    have hdisj : Disjoint (Finset.range K.k) (Finset.Ico K.k (n + K.k)) :=
      Finset.disjoint_left.mpr fun j hj1 hj2 => by
        simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
    rw [hu, Finset.sum_union hdisj]
    have s1 : ∑ j ∈ Finset.range K.k,
        (if Checkpoint.recentFirst (List.replicate n true ++ List.replicate K.k false) j then K.weight θ j else 0) = 0 := by
      refine Finset.sum_eq_zero fun j hj => ?_
      have hjk : j < (List.replicate K.k false).length := by simp [Finset.mem_range.mp hj]
      rw [Checkpoint.recentFirst_append_lt _ _ hjk, Checkpoint.recentFirst_replicate_false]
      simp
    have s2 : ∑ j ∈ Finset.Ico K.k (n + K.k),
        (if Checkpoint.recentFirst (List.replicate n true ++ List.replicate K.k false) j then K.weight θ j else 0) =
        K.S θ K.k - K.S θ (n + K.k) := by
      have hc : ∀ j ∈ Finset.Ico K.k (n + K.k),
          (if Checkpoint.recentFirst (List.replicate n true ++ List.replicate K.k false) j then K.weight θ j else 0) =
          K.weight θ j := by
        intro j hj
        have hj1 := (Finset.mem_Ico.mp hj).1
        have hj2 := (Finset.mem_Ico.mp hj).2
        have hjge : (List.replicate K.k false).length ≤ j := by simp [hj1]
        rw [Checkpoint.recentFirst_append_ge _ _ hjge, List.length_replicate,
          Checkpoint.recentFirst_replicate_lt n true (by omega)]
        simp
      rw [Finset.sum_congr rfl hc, sum_weight_ico K θ (by omega : K.k ≤ n + K.k), add_comm n K.k]
    linarith
  have hobs (n : ℕ) (θ : ℝ) (hθ : θ ∈ Icc a b) :
      |(K.S θ K.k - K.S θ (n + K.k)) - obs (q n)| ≤ (K.S a K.k - K.S b K.k) / 2 + δ := by
    have h := safe (List.replicate n true ++ List.replicate K.k false) θ hθ
    rw [hval θ n] at h
    simpa only [output, Checkpoint.run_append, List.length_append, List.length_replicate,
      zero_add, Checkpoint.run_path, q, obs, diam] using h
  obtain ⟨i, j, hne, hsame⟩ :=
    Fintype.exists_ne_map_eq_of_card_lt (fun i : Fin (K_st + 1) => q i) (by simp)
  have hgap : ∀ i₀ j₀ : Fin (K_st + 1), i₀ < j₀ → q i₀ = q j₀ → K.S b (K.k + K_st) ≤ 2 * δ := by
    intro i₀ j₀ hlt heq
    have hpump := orbit_pump_le (fun s => A.step () s true) q step obs (K.S_tendsto a ha)
      (fun n => hobs n b hb) (fun n => hobs n a ha) hlt heq
    exact (K.S_antitone_age b hb (by have := i₀.isLt; omega)).trans hpump
  rcases lt_trichotomy i j with hlt | heq | hgt
  · exact hgap i j hlt hsame
  · exact False.elim (hne heq)
  · exact hgap j i hgt hsame.symm

/-- Universal clocked ROBP forced-band lower bound: on a programmable `n`-bit block padded
with `0^n ++ 1^K.k` (total length `T ≥ K.k + 2 * n`), `LayerCollision.forced_band`
forces `n * weight b (K.k + 2 * n - 1) / 2 - δ ≤ 2 * K_st * weight a (K.k + n) + 2 * δ`. -/
theorem universal_forced_band_lower {δ : ℝ} (hd : 0 ≤ δ) {K_st : ℕ}
    (A : Clocked (Fin K_st) Bool ℝ)
    (safe : ∀ w, K.Accurate δ w (output A id w))
    {n T : ℕ} (hn : 0 < n) (hT : K.k + 2 * n ≤ T) :
    ∃ q : Fin K_st,
      ((n : ℝ) * K.weight b (K.k + 2 * n - 1)) / 2 - δ ≤
        A.read T q - (1 - (K.S a K.k + K.S b K.k) / 2) ∧
      A.read T q - (1 - (K.S a K.k + K.S b K.k) / 2) ≤
        2 * (K_st : ℝ) * K.weight a (K.k + n) + 2 * δ := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  let pre := List.replicate (T - K.k - 2 * n) false
  let probe := List.replicate n false ++ List.replicate K.k true
  let t₀ := T - K.k - 2 * n
  have hpre : pre.length = t₀ := List.length_replicate ..
  have hprobe : probe.length = n + K.k := by simp [probe]
  let start := run A id 0 A.start pre
  let R (t : ℕ) (q : Fin K_st) (c : ℕ) := ∃ u : List Bool, u.length = t ∧
    run A id t₀ start u = q ∧ u.count true = c
  let after (q : Fin K_st) := run A id (t₀ + n) q probe
  let mid : ℝ := 1 - (K.S a K.k + K.S b K.k) / 2
  let v (q : Fin K_st) := A.read T (after q) - mid
  let F : ℝ := K.weight b (K.k + 2 * n - 1)
  let S_hi : ℝ := K.weight a (K.k + n)
  have hF0 : 0 ≤ F := weight_nonneg K hb _
  have hS0 : 0 ≤ S_hi := weight_nonneg K ha _
  have step (t : ℕ) (q : Fin K_st) (h : Bool) :
      ∃ q', ∀ c, R t q c → R (t + 1) q' (c + h.toNat) := by
    refine ⟨A.step (t₀ + t) q h, ?_⟩
    rintro c ⟨u, hu, hrun, hcnt⟩
    refine ⟨u ++ [h], by simp [hu], by simp [Checkpoint.run_append, run, hu, hrun], ?_⟩
    cases h <;> simp [hcnt]
  have safeBand (q : Fin K_st) (c : ℕ) (reach : R n q c) : F * c - δ ≤ v q ∧ v q ≤ S_hi * c + 2 * δ := by
    obtain ⟨u, hu, hrun, hcnt⟩ := reach
    let w := pre ++ u ++ probe
    have hwlen : w.length = T := by simp [w, hpre, hu, hprobe]; omega
    have hafter : run A id 0 A.start w = after q := by
      change run A id 0 A.start ((pre ++ u) ++ probe) = _
      rw [Checkpoint.run_append A id 0 A.start (pre ++ u) probe, zero_add, List.length_append,
        hpre, hu, Checkpoint.run_append A id 0 A.start pre u, zero_add, hpre]
      simp only [after, start, hrun]
    have hacc := safe w
    have heval (θ : ℝ) (hθ : θ ∈ Icc a b) :
        K.eval θ w = (1 - K.S θ K.k) +
          ∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then K.weight θ (K.k + n + i) else 0 := by
      have hwu : w = pre ++ (u ++ probe) := by simp [w, List.append_assoc]
      rw [hwu, eval_zero_pad]
      have hup : (u ++ probe).length = K.k + n + n := by simp [hu, hprobe]; omega
      rw [eval_eq_range K θ (u ++ probe) hup.le]
      have hu1 : Finset.range (K.k + n + n) = Finset.range K.k ∪ Finset.Ico K.k (K.k + n + n) := by
        ext j; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
      have hd1 : Disjoint (Finset.range K.k) (Finset.Ico K.k (K.k + n + n)) :=
        Finset.disjoint_left.mpr fun j hj1 hj2 => by
          simp only [Finset.mem_range, Finset.mem_Ico] at hj1 hj2; omega
      have hu2 : Finset.Ico K.k (K.k + n + n) =
          Finset.Ico K.k (K.k + n) ∪ Finset.Ico (K.k + n) (K.k + n + n) := by
        ext j; simp only [Finset.mem_union, Finset.mem_Ico]; omega
      have hd2 : Disjoint (Finset.Ico K.k (K.k + n)) (Finset.Ico (K.k + n) (K.k + n + n)) :=
        Finset.disjoint_left.mpr fun j hj1 hj2 => by
          simp only [Finset.mem_Ico] at hj1 hj2; omega
      rw [hu1, Finset.sum_union hd1, hu2, Finset.sum_union hd2]
      have s1 : ∑ j ∈ Finset.range K.k, (if Checkpoint.recentFirst (u ++ probe) j then K.weight θ j else 0) =
          1 - K.S θ K.k := by
        have hc : ∀ j ∈ Finset.range K.k,
            (if Checkpoint.recentFirst (u ++ probe) j then K.weight θ j else 0) = K.weight θ j := by
          intro j hj
          have hjk : j < K.k := Finset.mem_range.mp hj
          have hjpr : j < probe.length := by rw [hprobe]; omega
          rw [Checkpoint.recentFirst_append_lt u probe hjpr]
          have hr : Checkpoint.recentFirst probe j = true := by
            dsimp only [probe]
            rw [Checkpoint.recentFirst_append_lt (List.replicate n false) (List.replicate K.k true) (by simpa using hjk)]
            simp [Checkpoint.recentFirst, List.reverse_replicate, hjk]
          simp [hr]
        rw [Finset.sum_congr rfl hc, sum_weight K θ K.k, K.S_zero θ hθ]
      have s2 : ∑ j ∈ Finset.Ico K.k (K.k + n),
          (if Checkpoint.recentFirst (u ++ probe) j then K.weight θ j else 0) = 0 := by
        refine Finset.sum_eq_zero fun j hj => ?_
        have hjk : K.k ≤ j := (Finset.mem_Ico.mp hj).1
        have hjpr : j < probe.length := by
          rw [hprobe]
          have := (Finset.mem_Ico.mp hj).2
          omega
        rw [Checkpoint.recentFirst_append_lt u probe hjpr]
        have hr : Checkpoint.recentFirst probe j = false := by
          dsimp only [probe]
          rw [Checkpoint.recentFirst_append_ge (List.replicate n false) (List.replicate K.k true) (by simpa using hjk)]
          exact Checkpoint.recentFirst_replicate_false _ _
        simp [hr]
      have s3 : ∑ j ∈ Finset.Ico (K.k + n) (K.k + n + n),
          (if Checkpoint.recentFirst (u ++ probe) j then K.weight θ j else 0) =
          ∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then K.weight θ (K.k + n + i) else 0 := by
        have hinj : ∀ j ∈ Finset.Ico (K.k + n) (K.k + n + n),
            (if Checkpoint.recentFirst (u ++ probe) j then K.weight θ j else 0) =
            if Checkpoint.recentFirst u (j - (K.k + n)) then K.weight θ j else 0 := by
          intro j hj
          have hj1 := (Finset.mem_Ico.mp hj).1
          have hjge : probe.length ≤ j := by rw [hprobe]; omega
          rw [Checkpoint.recentFirst_append_ge u probe hjge]
          rw [show probe.length = K.k + n by rw [hprobe]; omega]
        rw [Finset.sum_congr rfl hinj]
        refine Finset.sum_bij (fun j _ => j - (K.k + n)) ?_ ?_ ?_ ?_
        · intro j hj
          have := Finset.mem_Ico.mp hj
          exact Finset.mem_range.mpr (by omega)
        · intro j₁ hj₁ j₂ hj₂ eq
          have h1 := (Finset.mem_Ico.mp hj₁).1
          have h2 := (Finset.mem_Ico.mp hj₂).1
          omega
        · intro i hi
          have hin := Finset.mem_range.mp hi
          exact ⟨K.k + n + i, Finset.mem_Ico.mpr ⟨by omega, by omega⟩, by omega⟩
        · intro j hj
          have h1 := (Finset.mem_Ico.mp hj).1
          have : K.k + n + (j - (K.k + n)) = j := by omega
          rw [this]
      linarith
    have hsum_count :
        (∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then (1 : ℝ) else 0) = (c : ℝ) := by
      have hrf : (∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then (1 : ℝ) else 0) =
          (u.reverse.count true : ℝ) := by
        simpa only [hu] using Checkpoint.count_recentFirst u
      rw [hrf, List.count_reverse, hcnt]
    have hlow_sum : F * (c : ℝ) ≤
        ∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then K.weight b (K.k + n + i) else 0 := by
      have hpt (i : ℕ) (hi : i ∈ Finset.range n) :
          (if Checkpoint.recentFirst u i then F else 0) ≤
          if Checkpoint.recentFirst u i then K.weight b (K.k + n + i) else 0 := by
        have hin := Finset.mem_range.mp hi
        split
        · exact K.weight_antitone_b (K.k + n + i) (K.k + 2 * n - 1) (by omega) (by omega)
        · exact le_rfl
      have hmul : F * (c : ℝ) = ∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then F else 0 := by
        rw [← hsum_count, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by split <;> ring
      rw [hmul]
      exact Finset.sum_le_sum hpt
    have hhi_sum :
        (∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then K.weight a (K.k + n + i) else 0) ≤
        S_hi * (c : ℝ) := by
      have hpt (i : ℕ) (hi : i ∈ Finset.range n) :
          (if Checkpoint.recentFirst u i then K.weight a (K.k + n + i) else 0) ≤
          if Checkpoint.recentFirst u i then S_hi else 0 := by
        split
        · exact K.weight_antitone_a (K.k + n) (K.k + n + i) (by omega) (by omega)
        · exact le_rfl
      have hmul : (∑ i ∈ Finset.range n, if Checkpoint.recentFirst u i then S_hi else 0) = S_hi * (c : ℝ) := by
        rw [← hsum_count, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by split <;> ring
      exact (Finset.sum_le_sum hpt).trans_eq hmul
    have hVb := (abs_le.mp (hacc b hb)).2
    have hVa := (abs_le.mp (hacc a ha)).1
    rw [heval b hb] at hVb
    rw [heval a ha] at hVa
    have houtput : output A id w = A.read T (after q) := by
      simp only [output, id_eq, hwlen, hafter]
    rw [houtput] at hVb hVa
    unfold diam at hVb hVa
    dsimp only [mid, v]
    constructor <;> linarith
  have hKpos : 0 < K_st := Nat.zero_lt_of_lt A.start.isLt
  obtain ⟨q, hql, hqr⟩ := LayerCollision.forced_band K_st n hKpos R
    ⟨start, [], rfl, rfl, rfl⟩ step v F S_hi δ hF0 hS0 safeBand
  refine ⟨after q, ?_, ?_⟩
  · simpa [F, mul_comm] using hql
  · dsimp only [v, S_hi, mid] at hqr
    linarith

/-- Pay-ratio formulation of `universal_forced_band_lower`: expresses the clocked lower
bound directly via `1 / K.payRatio (K.k + n)`. -/
theorem subcritical_payRatio_lower {δ : ℝ} (hd : 0 ≤ δ) {K_st : ℕ}
    (A : Clocked (Fin K_st) Bool ℝ) (safe : ∀ w, K.Accurate δ w (output A id w))
    {n T : ℕ} (hn : 0 < n) (hT : K.k + 2 * n ≤ T)
    (h12 : 12 * δ ≤ (n : ℝ) * K.weight b (K.k + 2 * n - 1))
    (hWa : 0 < K.weight a (K.k + n)) (hSb : 0 < K.S b (K.k + n)) :
    (((n : ℝ) * K.weight b (K.k + 2 * n - 1) / K.S b (K.k + n)) /
      (8 * K.payRatio (K.k + n))) ≤ (K_st : ℝ) := by
  obtain ⟨q, hql, _⟩ := K.universal_forced_band_lower hd A safe hn hT
  have hmain : ((n : ℝ) * K.weight b (K.k + 2 * n - 1)) / 4 ≤
      2 * (K_st : ℝ) * K.weight a (K.k + n) := by linarith
  have hRpos : 0 < K.payRatio (K.k + n) := div_pos hWa hSb
  have hEq : K.S b (K.k + n) * K.payRatio (K.k + n) = K.weight a (K.k + n) := by
    unfold payRatio
    field_simp [hSb.ne']
  have hden : 0 < 8 * (K.S b (K.k + n) * K.payRatio (K.k + n)) :=
    mul_pos (by norm_num) (mul_pos hSb hRpos)
  have hdiv : ((n : ℝ) * K.weight b (K.k + 2 * n - 1)) /
      (8 * (K.S b (K.k + n) * K.payRatio (K.k + n))) ≤ (K_st : ℝ) := by
    rw [div_le_iff₀ hden, hEq]
    linarith
  refine le_of_eq_of_le ?_ hdiv
  field_simp [hSb.ne', hRpos.ne']

/-! ## Universal sparse-event periodic / clocked upper bound for lag-1 kernels with gain -/

section SparseEventUpper

private theorem S_gain (_hk1 : K.k = 1) {κ : ℝ} (_hκ : 1 < κ)
    (hgain : ∀ j, 1 ≤ j → κ * K.weight b j ≤ K.weight a j) {m : ℕ} (hm : 1 ≤ m) :
    κ * K.S b m ≤ K.S a m := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  have hstep : ∀ N ≥ m, κ * (K.S b m - K.S b N) ≤ K.S a m - K.S a N := by
    intro N hN
    rw [← K.sum_weight_ico b hN, ← K.sum_weight_ico a hN, Finset.mul_sum]
    exact Finset.sum_le_sum fun j hj => hgain j (hm.trans (Finset.mem_Ico.mp hj).1)
  have htb : Tendsto (fun N => κ * (K.S b m - K.S b N)) atTop (𝓝 (κ * (K.S b m - 0))) :=
    tendsto_const_nhds.mul (tendsto_const_nhds.sub (K.S_tendsto b hb))
  have hta : Tendsto (fun N => K.S a m - K.S a N) atTop (𝓝 (K.S a m - 0)) :=
    tendsto_const_nhds.sub (K.S_tendsto a ha)
  have hev : ∀ᶠ N in atTop, κ * (K.S b m - K.S b N) ≤ K.S a m - K.S a N :=
    eventually_atTop.mpr ⟨m, hstep⟩
  simpa only [sub_zero] using le_of_tendsto_of_tendsto htb hta hev

def tailMass (θ : ℝ) (j : ℕ) : List Bool → Bool → ℝ
  | [], pad => if pad then K.S θ j else 0
  | h :: t, pad => (if h then K.weight θ j else 0) + tailMass θ (j + 1) t pad

private theorem tailMass_range {θ : ℝ} (hθ : θ ∈ Icc a b) (xs : List Bool) (j : ℕ) (pad : Bool) :
    0 ≤ K.tailMass θ j xs pad ∧ K.tailMass θ j xs pad ≤ K.S θ j := by
  induction xs generalizing j with
  | nil => cases pad <;> simp [tailMass, K.S_nonneg θ hθ j]
  | cons h t ih =>
    have H := ih (j + 1)
    cases h <;> simp only [tailMass, weight, ite_true, ite_false, Bool.false_eq_true, zero_add] <;>
      constructor <;> linarith [H.1, H.2, K.S_antitone_age θ hθ (Nat.le_succ j), K.S_nonneg θ hθ (j + 1)]

private theorem tailMass_append (θ : ℝ) (u v : List Bool) (j : ℕ) (pad : Bool) :
    K.tailMass θ j (u ++ v) pad = K.tailMass θ j u false + K.tailMass θ (j + u.length) v pad := by
  induction u generalizing j with
  | nil => simp [tailMass]
  | cons h t ih =>
    simp only [List.cons_append, tailMass, List.length_cons, ih, add_assoc, Nat.add_comm 1 t.length]

private theorem tailMass_compl (θ : ℝ) (xs : List Bool) (j : ℕ) :
    K.tailMass θ j xs false + K.tailMass θ j (xs.map (!·)) true = K.S θ j := by
  induction xs generalizing j with
  | nil => simp [tailMass]
  | cons c cs ih =>
    have H := ih (j + 1)
    cases c <;> simp only [List.map_cons, Bool.not_false, Bool.not_true, tailMass,
      Bool.false_eq_true, ite_false, ite_true, zero_add] <;> unfold weight at H ⊢ <;> linarith

private theorem tailMass_anti {θ : ℝ} (hθ : θ ∈ Icc a b) (hk1 : K.k = 1) (xs : List Bool)
    (j : ℕ) (hj : 1 ≤ j) (pad : Bool) :
    K.tailMass b j xs pad ≤ K.tailMass θ j xs pad ∧ K.tailMass θ j xs pad ≤ K.tailMass a j xs pad := by
  induction xs generalizing j with
  | nil =>
    have hk_j : K.k ≤ j := by omega
    cases pad
    · simp [tailMass]
    · simp only [tailMass, ite_true]
      exact K.S_above_k hθ hk_j
  | cons h t ih =>
    have hk_j : K.k ≤ j := by omega
    have H := ih (j + 1) (by omega)
    have hc := K.above_cross j hk_j θ hθ
    cases h <;> simp only [tailMass, weight, ite_true, ite_false, Bool.false_eq_true, zero_add] <;>
      constructor <;> linarith [H.1, H.2, hc.1, hc.2]

private theorem tailMass_gain (hk1 : K.k = 1) {κ : ℝ} (hκ : 1 < κ)
    (hgain : ∀ j, 1 ≤ j → κ * K.weight b j ≤ K.weight a j) (xs : List Bool)
    (j : ℕ) (hj : 1 ≤ j) (pad : Bool) :
    κ * K.tailMass b j xs pad ≤ K.tailMass a j xs pad := by
  induction xs generalizing j with
  | nil =>
    cases pad
    · simp [tailMass]
    · simpa [tailMass] using K.S_gain hk1 hκ hgain hj
  | cons h t ih =>
    have H := ih (j + 1) (by omega)
    cases h
    · simp only [tailMass, Bool.false_eq_true, ite_false, zero_add]; exact H
    · have hg := hgain j hj
      simp only [tailMass, ite_true, mul_add]
      linarith

def kDeficit (θ : ℝ) (w : List Bool) : ℝ :=
  K.tailMass θ 1 (w.reverse.tail.map (fun u => u == Checkpoint.newest w)) (!Checkpoint.newest w)

private theorem kDeficit_orientation {θ : ℝ} (hθ : θ ∈ Icc a b) (w : List Bool) :
    K.eval θ w = Checkpoint.reflect (Checkpoint.newest w) (K.S θ 1 - K.kDeficit θ w) := by
  unfold eval kDeficit
  have hb (t : List Bool) (j : ℕ) :
      (∑ i ∈ Finset.range t.length, if t[i]?.getD false then K.weight θ (j + i) else 0) =
      K.tailMass θ j t false := by
    induction t generalizing j with
    | nil => simp [tailMass]
    | cons h ts ih =>
      rw [List.length_cons, Finset.sum_range_succ']
      have ih' : (∑ x ∈ Finset.range ts.length,
          if (h :: ts)[x + 1]?.getD false then K.weight θ (j + (x + 1)) else 0) =
          K.tailMass θ (j + 1) ts false := by
        have hc : ∀ x ∈ Finset.range ts.length,
            (if (h :: ts)[x + 1]?.getD false then K.weight θ (j + (x + 1)) else 0) =
            (if ts[x]?.getD false then K.weight θ ((j + 1) + x) else 0) := by
          intro x _
          simp only [List.getElem?_cons_succ, Nat.add_assoc, Nat.add_comm 1]
        rw [Finset.sum_congr rfl hc, ih (j + 1)]
      rw [ih', List.getElem?_cons_zero]
      cases h <;> simp [tailMass, add_comm]
  have hS01 : K.weight θ 0 = 1 - K.S θ 1 := by
    unfold weight; rw [K.S_zero θ hθ]
  have hr : w.length = w.reverse.length := List.length_reverse.symm
  rw [hr]
  cases hrev : w.reverse with
  | nil =>
    have hw : w = [] := List.reverse_eq_nil_iff.mp hrev
    subst hw
    simp [Checkpoint.newest, Checkpoint.reflect, tailMass]
  | cons hd tl =>
    rw [List.length_cons, Finset.sum_range_succ']
    have hfront : (if Checkpoint.recentFirst w 0 then K.weight θ 0 else 0) =
        if hd then K.weight θ 0 else 0 := by
      simp [Checkpoint.recentFirst, hrev]
    have htail : (∑ x ∈ Finset.range tl.length,
        if Checkpoint.recentFirst w (x + 1) then K.weight θ (x + 1) else 0) =
        K.tailMass θ 1 tl false := by
      have hc : ∀ x ∈ Finset.range tl.length,
          (if Checkpoint.recentFirst w (x + 1) then K.weight θ (x + 1) else 0) =
          (if tl[x]?.getD false then K.weight θ (1 + x) else 0) := by
        intro x _; simp [Checkpoint.recentFirst, hrev, Nat.add_comm]
      rw [Finset.sum_congr rfl hc, hb tl 1]
    have hsum_eq :
        (∑ x ∈ Finset.range tl.length, if Checkpoint.recentFirst w (x + 1) then K.weight θ (x + 1) else 0) +
        (if Checkpoint.recentFirst w 0 then K.weight θ 0 else 0) =
        K.tailMass θ 1 tl false + (if hd then 1 - K.S θ 1 else 0) := by
      rw [htail, hfront, hS01]
    rw [hsum_eq]
    cases hd
    · simp only [Checkpoint.newest, hrev, Checkpoint.reflect, List.headD_cons, List.tail_cons,
        Bool.false_eq_true, ite_false, add_zero, Bool.not_false]
      have hm : tl.map (fun u => u == false) = tl.map (!·) := by
        refine List.map_congr_left fun u _ => by cases u <;> rfl
      rw [hm]
      linarith [K.tailMass_compl θ tl 1]
    · simp only [Checkpoint.newest, hrev, Checkpoint.reflect, List.headD_cons, List.tail_cons,
        ite_true, Bool.not_true]
      have hm : tl.map (fun u => u == true) = tl := by simp
      rw [hm]
      ring

private theorem kCorrection_iff (hk1 : K.k = 1) {δ v : ℝ} (w : List Bool) :
    K.Accurate δ w (Checkpoint.reflect (Checkpoint.newest w) ((K.S a 1 + K.S b 1) / 2 - v)) ↔
    K.kDeficit b w - δ ≤ v ∧ v ≤ K.kDeficit a w + δ := by
  have eq (θ : ℝ) (hθ : θ ∈ Icc a b) :
      |K.eval θ w - Checkpoint.reflect (Checkpoint.newest w) ((K.S a 1 + K.S b 1) / 2 - v)| =
      |(K.S θ 1 - K.kDeficit θ w) - ((K.S a 1 + K.S b 1) / 2 - v)| := by
    rw [K.kDeficit_orientation hθ]
    cases Checkpoint.newest w <;> simp [Checkpoint.reflect, abs_sub_comm]
  constructor
  · intro h
    have ha' := h a ⟨le_rfl, K.hab.le⟩
    have hb' := h b ⟨K.hab.le, le_rfl⟩
    rw [eq a ⟨le_rfl, K.hab.le⟩, abs_le] at ha'
    rw [eq b ⟨K.hab.le, le_rfl⟩, abs_le] at hb'
    unfold diam at ha' hb'
    rw [hk1] at ha' hb'
    constructor <;> linarith [ha'.2, hb'.1]
  · intro hv θ hθ
    let mxs := w.reverse.tail.map (fun u => u == Checkpoint.newest w)
    have hDiff : K.S b 1 - K.kDeficit b w ≤ K.S θ 1 - K.kDeficit θ w ∧
        K.S θ 1 - K.kDeficit θ w ≤ K.S a 1 - K.kDeficit a w := by
      cases hp : Checkpoint.newest w
      · have hmxs : w.reverse.tail.map (fun u => u == false) = mxs := by
          dsimp only [mxs]; rw [hp]
        have hnot : (mxs.map (!·)).map (!·) = mxs := by
          simp [List.map_map, Function.comp_def]
        have hEq (θ' : ℝ) : K.S θ' 1 - K.kDeficit θ' w = K.tailMass θ' 1 (mxs.map (!·)) false := by
          unfold kDeficit
          have hc := K.tailMass_compl θ' (mxs.map (!·)) 1
          rw [hnot] at hc
          rw [hp, hmxs]
          simp only [Bool.not_false]
          linarith
        rw [hEq b, hEq θ, hEq a]
        exact K.tailMass_anti hθ hk1 (mxs.map (!·)) 1 le_rfl false
      · have hmxs : w.reverse.tail.map (fun u => u == true) = mxs := by
          dsimp only [mxs]; rw [hp]
        have hEq (θ' : ℝ) : K.S θ' 1 - K.kDeficit θ' w = K.tailMass θ' 1 (mxs.map (!·)) true := by
          unfold kDeficit
          have hc := K.tailMass_compl θ' mxs 1
          rw [hp, hmxs]
          simp only [Bool.not_true]
          linarith
        rw [hEq b, hEq θ, hEq a]
        exact K.tailMass_anti hθ hk1 (mxs.map (!·)) 1 le_rfl true
    rw [eq θ hθ, abs_le]
    unfold diam
    rw [hk1]
    constructor <;> linarith [hv.1, hv.2, hDiff.1, hDiff.2]

private def kSelected (θ : ℝ) (j : ℕ) (xs : List Bool) (v : Bool) : ℝ :=
  K.tailMass θ j (xs.map (fun u => u == v)) (!v)

private theorem kSeek_bounds {θ : ℝ} (hθ : θ ∈ Icc a b) (_hk1 : K.k = 1) (v : Bool)
    (xs : List Bool) (j : ℕ) (hj : 1 ≤ j) :
    match Checkpoint.seek v xs with
    | none => K.kSelected θ j xs v = 0
    | some d => K.weight θ (j + d) ≤ K.kSelected θ j xs v ∧ K.kSelected θ j xs v ≤ K.S θ (j + d) := by
  induction xs generalizing j with
  | nil =>
    cases v
    · simp only [Checkpoint.seek, kSelected, List.map_nil, tailMass, weight, Bool.false_eq_true, ite_false,
        ite_true, Nat.add_zero, Bool.not_false]
      constructor
      · linarith [K.S_nonneg θ hθ (j + 1)]
      · exact le_rfl
    · simp [Checkpoint.seek, kSelected, tailMass]
  | cons h xs ih =>
    by_cases eq : h = v
    · subst h
      simp only [Checkpoint.seek, ite_true, Nat.add_zero, kSelected, List.map_cons, beq_self_eq_true, tailMass]
      have hh := K.tailMass_range hθ (xs.map (fun u => u == v)) (j + 1) (!v)
      constructor <;> unfold weight <;> linarith [hh.1, hh.2]
    · have hh := ih (j + 1) (by omega)
      cases e : Checkpoint.seek v xs with
      | none =>
        simpa [Checkpoint.seek, eq, e, kSelected, tailMass] using (by simpa [e] using hh : K.kSelected θ (j + 1) xs v = 0)
      | some d =>
        simp only [e] at hh
        simpa [Checkpoint.seek, eq, e, kSelected, tailMass, Nat.add_assoc, Nat.add_comm 1] using hh

private def kPartialMass {W : ℕ} (θ : ℝ) (j : ℕ) (f : Fin W → Bool) (v : Bool) : ℝ :=
  K.tailMass θ j (List.ofFn (fun i => f i == v)) false

private theorem kSplit_selected (W : ℕ) (xs : List Bool) (θ : ℝ) (j : ℕ) (v : Bool) :
    K.kSelected θ j xs v = K.kPartialMass θ j (Checkpoint.bitBuffer W xs) v + K.kSelected θ (j + W) (xs.drop W) v := by
  induction W generalizing j xs with
  | zero => simp [kPartialMass, tailMass]
  | succ W ih =>
    cases xs with
    | nil =>
      have h := ih [] (j + 1)
      cases v <;> simp [kSelected, kPartialMass, List.ofFn_succ, tailMass, Checkpoint.bitBuffer, weight] at h ⊢ <;>
        try simp only [Nat.add_right_comm j 1 W, ← Nat.add_assoc] at h ⊢
      all_goals linarith
    | cons b xs =>
      have h := ih xs (j + 1)
      simp only [kSelected, List.map_cons, tailMass, kPartialMass, List.ofFn_succ,
        Checkpoint.bitBuffer, Fin.val_zero, List.getElem?_cons_zero, Option.getD_some, Fin.val_succ,
        List.getElem?_cons_succ, List.drop_succ_cons] at h ⊢
      rw [Nat.add_right_comm j 1 W] at h
      rw [← Nat.add_assoc]
      linarith

private theorem kDeficit_past (w : List Bool) (θ : ℝ) :
    K.kDeficit θ w = K.kSelected θ 1 (Checkpoint.past w) (Checkpoint.newest w) := by
  cases h : w.reverse with
  | nil => simp [Checkpoint.past, h, kDeficit, Checkpoint.newest, kSelected]
  | cons b t =>
    cases b <;> simp [Checkpoint.past, h, kDeficit, Checkpoint.newest, kSelected, tailMass_append, tailMass, weight]
    have e := K.tailMass_append θ (t.map (!·)) [] 1 true
    simp [tailMass] at e
    linarith

private theorem kNear_window (hk1 : K.k = 1) {κ : ℝ} (hκ : 1 < κ)
    (hgain : ∀ j, 1 ≤ j → κ * K.weight b j ≤ K.weight a j)
    (hWbpos : ∀ j, 1 ≤ j → 0 < K.weight b j) (J : ℕ) :
    ∃ W : ℕ, ∀ xs h d, Checkpoint.seek h xs = some d → d ≤ J →
      K.kSelected b 1 xs h ≤ K.kPartialMass b 1 (Checkpoint.bitBuffer W xs) h + K.S b (W + 1) ∧
      K.kPartialMass b 1 (Checkpoint.bitBuffer W xs) h + K.S b (W + 1) ≤ K.kSelected a 1 xs h := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  let credit := (κ - 1) * K.weight b (1 + J)
  have hpos : 0 < credit := mul_pos (sub_pos.mpr hκ) (hWbpos (1 + J) (by omega))
  obtain ⟨W, hW⟩ := eventually_atTop.mp ((K.S_tendsto b hb).eventually_lt_const hpos)
  refine ⟨W, fun xs h d hd dJ => ?_⟩
  have hsplit := K.kSplit_selected W xs b 1 h
  rw [Nat.add_comm 1 W] at hsplit
  have hrem := K.tailMass_range hb ((xs.drop W).map (fun u => u == h)) (W + 1) (!h)
  change 0 ≤ K.kSelected b (W + 1) (xs.drop W) h ∧ K.kSelected b (W + 1) (xs.drop W) h ≤ K.S b (W + 1) at hrem
  have hlo := K.kSeek_bounds hb hk1 h xs 1 le_rfl
  rw [hd] at hlo
  have hminTap : K.weight b (1 + J) ≤ K.weight b (1 + d) :=
    K.weight_antitone_b (1 + d) (1 + J) (by omega) (by omega)
  have hga := K.tailMass_gain hk1 hκ hgain (xs.map (fun u => u == h)) 1 le_rfl (!h)
  change κ * K.kSelected b 1 xs h ≤ K.kSelected a 1 xs h at hga
  have hmargin := mul_le_mul_of_nonneg_left (hminTap.trans hlo.1) (sub_nonneg.mpr hκ.le)
  have henough := hW (W + 1) (by omega)
  dsimp only [credit] at henough
  constructor <;> linarith [hrem.1, hrem.2]

private abbrev KSingleState (W n : ℕ) := Bool × Bool × AgeLadder.Label n × (Fin W → Bool)

private def kSingle {P n : ℕ} [NeZero P] (W : ℕ) (L : AgeLadder.Schedule P n)
    (read : KSingleState W n → ℝ) : Periodic P (KSingleState W n) Bool ℝ where
  start := (false, false, none, fun _ => false)
  step p
    | (prev, now, q, f), h =>
      (now, h, L.advance ((p.val + 1) % P) (if now = prev then q else L.enter 0 (p.val % P)), Checkpoint.bitPush now f)
  read _ := read

private def KSingleInv {P n : ℕ} (W : ℕ) (L : AgeLadder.Schedule P n) (w : List Bool) :
    KSingleState W n → Prop
  | (prev, now, q, f) => prev = (Checkpoint.past w).headD false ∧ now = Checkpoint.newest w ∧
    (match Checkpoint.seek (!prev) (Checkpoint.past w) with
      | none => q = none
      | some j => ∃ s, s + j = w.length ∧ L.Valid s w.length q) ∧
    f = Checkpoint.bitBuffer W (Checkpoint.past w)

private theorem kSingle_inv {P n : ℕ} [NeZero P] (W : ℕ) (L : AgeLadder.Schedule P n)
    (read : KSingleState W n → ℝ) (w : List Bool) :
    let A := kSingle W L read
    KSingleInv W L w (run A (phase P) 0 A.start w) := by
  let A := kSingle W L read
  change KSingleInv W L w (run A (phase P) 0 A.start w)
  induction w using List.reverseRecOn with
  | nil => exact ⟨rfl, rfl, rfl, by funext i; simp [A, kSingle, Checkpoint.past, Checkpoint.bitBuffer]⟩
  | append_singleton w h ih =>
    rw [Checkpoint.run_append, zero_add]
    generalize eqn : run A (phase P) 0 A.start w = st at *
    obtain ⟨prev, now, q, f⟩ := st
    obtain ⟨hp, hn, hq, hf⟩ := ih
    change KSingleInv W L (w ++ [h]) (A.step (phase P w.length) (prev, now, q, f) h)
    have hPpos : 0 < P := NeZero.pos P
    have hphase : (phase P w.length).val = w.length % P := by simp [phase]
    have hmod_next : (w.length % P + 1) % P = (w.length + 1) % P := by
      simp [Nat.add_mod]
    have hmod_cur : (w.length % P) % P = w.length % P := Nat.mod_mod _ _
    simp only [A, kSingle, KSingleInv, hphase, hmod_next, hmod_cur, Checkpoint.past_snoc,
      Checkpoint.newest_snoc, List.headD_cons, List.length_append, List.length_singleton,
      Checkpoint.bitBuffer_push, ← hn, ← hf, and_true, true_and]
    have hneg (v : Bool) : v ≠ !v := by cases v <;> decide
    by_cases eq : now = prev
    · rw [eq]
      simp only [Checkpoint.seek, ite_eq_right (hneg prev), ite_true]
      cases eSeek : Checkpoint.seek (!prev) (Checkpoint.past w) with
      | none =>
        rw [eSeek] at hq
        subst q
        simp [AgeLadder.Schedule.advance]
      | some j =>
        rw [eSeek] at hq
        obtain ⟨s, hst, hval⟩ := hq
        exact ⟨s, by omega, L.tick hval⟩
    · have hflip : (!now) = prev := by cases now <;> cases prev <;> simp at eq ⊢
      have hlast : Checkpoint.seek prev (Checkpoint.past w) = some 0 := hp ▸ Checkpoint.seek_head (Checkpoint.past w)
      simp only [Checkpoint.seek, hflip, hlast, ite_eq_right eq]
      exact ⟨w.length, by omega, L.tick (L.reset w.length)⟩

/-- Universal periodic/clocked sparse-event upper bound for lag-1 kernels with uniform gain:
if `K.k = 1`, `∀ j ≥ 1, κ * weight b j ≤ weight a j`, `∀ j ≥ 1, 0 < weight b j`, and an
`AgeLadder.Schedule P n` covers the horizon `K.S b (L.p n + 1) ≤ δ` while each row above `J`
pays `K.S b (L.p i + 1) ≤ K.weight a (1 + d)` for every covered age `d`, then a deterministic
`P`-periodic predictor achieves `K.Accurate δ` with `O(n + 1)` states. -/
theorem universal_sparse_event_upper (hk1 : K.k = 1) {κ : ℝ} (hκ : 1 < κ)
    (hgain : ∀ j, 1 ≤ j → κ * K.weight b j ≤ K.weight a j)
    (hWbpos : ∀ j, 1 ≤ j → 0 < K.weight b j) (J : ℕ) :
    ∃ S_const > (0 : ℝ), ∀ {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (δ : ℝ),
      K.S b (L.p n + 1) ≤ δ →
      (∀ i : Fin n, L.p i + 2 * L.w i ≤ J ∨
        ∀ d, L.p i ≤ d → d < L.p i + 2 * L.w i → K.S b (L.p i + 1) ≤ K.weight a (1 + d)) →
      ∃ (K_st : ℕ) (A : Periodic P (Fin K_st) Bool ℝ),
        (K_st : ℝ) ≤ S_const * (n + 1) ∧
        ∀ w, K.Accurate δ w (output A (phase P) w) := by
  have ha : a ∈ Icc a b := ⟨le_rfl, K.hab.le⟩
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  obtain ⟨W, hnear⟩ := K.kNear_window hk1 hκ hgain hWbpos J
  refine ⟨8 * (2 : ℝ) ^ W, by positivity, ?_⟩
  intro P n hP L δ hold hrows
  let read : KSingleState W n → ℝ
    | (prev, h, q, f) =>
      let v₀ := K.kPartialMass b 1 f h + K.S b (W + 1)
      let v := if h = prev then v₀ else
        match q with
        | none => 0
        | some (i, _) => if L.p i + 2 * L.w i ≤ J then v₀ else K.S b (L.p i + 1)
      Checkpoint.reflect h ((K.S a 1 + K.S b 1) / 2 - v)
  let A := kSingle W L read
  let e := Fintype.equivFin (KSingleState W n)
  refine ⟨_, Checkpoint.relabel A e, ?_, ?_⟩
  · have hcard : Fintype.card (KSingleState W n) = 2 * (2 * ((2 * n + 1) * 2 ^ W)) := by
      simp [KSingleState, AgeLadder.Label, Fintype.card_prod, Fintype.card_bool,
        Fintype.card_option, Fintype.card_fin]
      ring
    rw [hcard]
    push_cast
    nlinarith [show (0 : ℝ) ≤ (2 : ℝ) ^ W by positivity]
  intro w
  rw [Checkpoint.relabel_output]
  have hinv := kSingle_inv W L read w
  change KSingleInv W L w (run A (phase P) 0 A.start w) at hinv
  generalize eqn : run A (phase P) 0 A.start w = st at hinv
  obtain ⟨prev, h, q, f⟩ := st
  obtain ⟨hp, hh, hq, hf⟩ := hinv
  change K.Accurate δ w (read (run A (phase P) 0 A.start w))
  rw [eqn]
  simp only [read]
  rw [hh, K.kCorrection_iff hk1, K.kDeficit_past, K.kDeficit_past, ← hh, hf]
  have hd : 0 ≤ δ := (K.S_nonneg b hb _).trans hold
  by_cases eq : h = prev
  · have hzero : Checkpoint.seek h (Checkpoint.past w) = some 0 := by rw [eq, hp]; exact Checkpoint.seek_head _
    have hok := hnear _ _ _ hzero (Nat.zero_le _)
    simp only [ite_eq_left eq]
    constructor <;> linarith [hok.1, hok.2]
  · rw [ite_eq_right eq]
    have hother : (!prev) = h := by cases prev <;> cases h <;> simp at eq ⊢
    rw [hother] at hq
    have hlower := K.kSeek_bounds ha hk1 h (Checkpoint.past w) 1 le_rfl
    have hupper := K.kSeek_bounds hb hk1 h (Checkpoint.past w) 1 le_rfl
    cases eAge : Checkpoint.seek h (Checkpoint.past w) with
    | none =>
      rw [eAge] at hlower hupper hq
      change q = none at hq
      subst q
      simp only [hlower, hupper]
      constructor <;> linarith
    | some d =>
      rw [eAge] at hlower hupper hq
      obtain ⟨s, hst, hval⟩ := hq
      cases q with
      | none =>
        change s + L.p n ≤ w.length at hval
        have hminAge : L.p n + 1 ≤ 1 + d := by omega
        have heb := hupper.2.trans ((K.S_antitone_age b hb hminAge).trans hold)
        have hda : 0 ≤ K.kSelected a 1 (Checkpoint.past w) h :=
          (K.weight_nonneg ha _).trans hlower.1
        constructor <;> linarith
      | some pair =>
        obtain ⟨i, sealed⟩ := pair
        obtain ⟨r, _, _, hrr, hlo, hhi, _⟩ := hval
        have hds : L.p i ≤ d := by omega
        have hdd : d < L.p i + 2 * L.w i := by omega
        by_cases hsmall : L.p i + 2 * L.w i ≤ J
        · simp only [ite_eq_left hsmall]
          have hok := hnear _ _ _ eAge (by omega)
          constructor <;> linarith [hok.1, hok.2]
        · simp only [ite_eq_right hsmall]
          have heb := hupper.2.trans (K.S_antitone_age b hb (show L.p i + 1 ≤ 1 + d by omega))
          have hea := ((hrows i).resolve_left hsmall d hds hdd).trans hlower.1
          constructor <;> linarith

/-- Geometric-payment clocked upper bound: if `K.k = 1`, uniform gain `κ > 1`, positive
`weight b`, and there exists `r > 1, J₀` with `K.S b (p + 1) ≤ K.weight a (1 + ⌊r * (p + 1)⌋₊)`
for all `p ≥ J₀`, then every precision horizon `H` with `K.S b H ≤ δ` admits a clocked
predictor of size `≤ C * (Real.log (H + 1 : ℝ) + 1)`. -/
theorem supercritical_geometric_upper (hk1 : K.k = 1) {κ : ℝ} (hκ : 1 < κ)
    (hgain : ∀ j, 1 ≤ j → κ * K.weight b j ≤ K.weight a j)
    (hWbpos : ∀ j, 1 ≤ j → 0 < K.weight b j)
    {r : ℝ} (hr : 1 < r) (J₀ : ℕ)
    (hpay : ∀ p : ℕ, J₀ ≤ p → K.S b (p + 1) ≤ K.weight a (1 + ⌊r * ((p : ℝ) + 1)⌋₊)) :
    ∃ C > (0 : ℝ), ∀ (H : ℕ) (δ : ℝ), K.S b H ≤ δ →
      ∃ (K_st : ℕ) (A : Clocked (Fin K_st) Bool ℝ),
        (K_st : ℝ) ≤ C * (Real.log (H + 1 : ℝ) + 1) ∧
        ∀ w, K.Accurate δ w (output A id w) := by
  have hb : b ∈ Icc a b := ⟨K.hab.le, le_rfl⟩
  let ε := r - 1
  have hε0 : 0 < ε := sub_pos.mpr hr
  let slack (p : ℕ) : ℕ := max 1 ⌊ε * ((p : ℝ) + 1)⌋₊
  have hpos (p : ℕ) : 1 ≤ slack p := le_max_left ..
  have hmono : Monotone slack := fun i j le =>
    max_le_max_left _ (Nat.floor_mono (mul_le_mul_of_nonneg_left
      (by exact_mod_cast Nat.succ_le_succ le) hε0.le))
  let J₁ := max J₀ (Nat.ceil (1 / ε))
  let J := J₁ + slack J₁ + 1
  obtain ⟨S_const, hS_const_pos, hbuild⟩ := K.universal_sparse_event_upper hk1 hκ hgain hWbpos J
  have hlr : 0 < Real.log r := Real.log_pos hr
  refine ⟨S_const * (4 * (1 + 1 / Real.log r) + 1), by positivity, ?_⟩
  intro H δ hδ
  let G := Nat.ceil (Real.log (H + 1 : ℝ) / Real.log r)
  let cap := H.log2 + 1
  let P := 2 ^ cap
  have : NeZero P := ⟨(Nat.two_pow_pos _).ne'⟩
  let L := AgeLadder.build hmono hpos cap (4 * G)
  have hgrow (i : ℕ) : r ^ i ≤ (AgeLadder.greedy slack i : ℝ) + 1 := by
    induction i with
    | zero => simp [AgeLadder.greedy]
    | succ i ih =>
      let p := AgeLadder.greedy slack i
      have hlow := Nat.lt_floor_add_one (ε * ((p : ℝ) + 1))
      have hle : (⌊ε * ((p : ℝ) + 1)⌋₊ : ℝ) ≤ slack p := Nat.cast_le.mpr (le_max_right ..)
      change r ^ (i + 1) ≤ ((p + slack p + 1 : ℕ) : ℝ) + 1
      rw [pow_succ']
      push_cast
      have h1 : (p : ℝ) + 1 + ε * ((p : ℝ) + 1) = r * ((p : ℝ) + 1) := by dsimp [ε]; ring
      nlinarith [mul_le_mul_of_nonneg_left ih (zero_lt_one.trans hr).le]
  have hrc : H ≤ AgeLadder.greedy slack G := by
    have hpow : (H + 1 : ℝ) ≤ r ^ G := by
      have lo := (div_le_iff₀ hlr).mp (Nat.le_ceil (Real.log (H + 1 : ℝ) / Real.log r))
      have hlog_le : Real.log (H + 1 : ℝ) ≤ Real.log (r ^ G) := by
        rw [Real.log_pow]
        exact lo
      exact (Real.log_le_log_iff (by positivity) (pow_pos (zero_lt_one.trans hr) G)).mp hlog_le
    exact_mod_cast (show (H : ℝ) ≤ AgeLadder.greedy slack G by linarith [hgrow G])
  have hreach : H ≤ L.p (4 * G) := by
    change H ≤ AgeLadder.row slack cap (4 * G)
    simpa only [min_eq_left hrc] using
      AgeLadder.greedy_comparison hmono hpos cap H Nat.lt_log2_self.le G
  have hrows : ∀ i : Fin (4 * G),
      L.p i + 2 * L.w i ≤ J ∨
      ∀ d, L.p i ≤ d → d < L.p i + 2 * L.w i → K.S b (L.p i + 1) ≤ K.weight a (1 + d) := by
    intro i
    have hbud := AgeLadder.width_budget hpos cap (L.p i)
    change L.p i + 2 * L.w i - 1 ≤ L.p i + slack (L.p i) at hbud
    by_cases hsmall : L.p i ≤ J₁
    · left
      have hm := hmono hsmall
      dsimp only [J]; omega
    · right
      intro d _ hdd
      have hge1 : 1 / ε ≤ (L.p i : ℝ) :=
        (Nat.le_ceil (1 / ε)).trans (by exact_mod_cast (show Nat.ceil (1 / ε) ≤ L.p i by
          have : J₁ ≤ L.p i := by omega
          dsimp only [J₁] at this
          exact (le_max_right ..).trans this))
      have h1le : 1 ≤ ε * ((L.p i : ℝ) + 1) := by
        have := (div_le_iff₀ hε0).mp hge1
        nlinarith
      have hfl1 : 1 ≤ ⌊ε * ((L.p i : ℝ) + 1)⌋₊ := Nat.le_floor (by simpa using h1le)
      have hslack_eq : slack (L.p i) = ⌊ε * ((L.p i : ℝ) + 1)⌋₊ := max_eq_right hfl1
      have hd_le_real : (d : ℝ) ≤ (L.p i : ℝ) + ε * ((L.p i : ℝ) + 1) := by
        have hd_nat : d ≤ L.p i + slack (L.p i) := by omega
        have hfl_le : (⌊ε * ((L.p i : ℝ) + 1)⌋₊ : ℝ) ≤ ε * ((L.p i : ℝ) + 1) := Nat.floor_le (by positivity)
        have hd_cast : (d : ℝ) ≤ (L.p i : ℝ) + (slack (L.p i) : ℝ) := by exact_mod_cast hd_nat
        rw [hslack_eq] at hd_cast
        linarith
      have hd_lt_r : (d : ℝ) + 1 ≤ r * ((L.p i : ℝ) + 1) := by
        have heq : (L.p i : ℝ) + ε * ((L.p i : ℝ) + 1) + 1 = r * ((L.p i : ℝ) + 1) := by
          dsimp [ε]; ring
        linarith
      have hd_nat_le : d ≤ ⌊r * ((L.p i : ℝ) + 1)⌋₊ := by
        by_cases hd0 : d = 0
        · subst hd0; exact Nat.zero_le _
        · have : (d : ℝ) ≤ r * ((L.p i : ℝ) + 1) := by linarith
          exact Nat.le_floor this
      have hJi : J₁ ≤ L.p i := by omega
      dsimp only [J₁] at hJi
      have hpay_i := hpay (L.p i) ((le_max_left ..).trans hJi)
      have hanti := K.weight_antitone_a (1 + d) (1 + ⌊r * ((L.p i : ℝ) + 1)⌋₊)
        (by omega) (by omega)
      exact hpay_i.trans hanti
  have hold : K.S b (L.p (4 * G) + 1) ≤ δ :=
    (K.S_antitone_age b hb (by omega : H ≤ L.p (4 * G) + 1)).trans hδ
  obtain ⟨K_st, A, hKbud, hAsafe⟩ := hbuild L δ hold hrows
  refine ⟨K_st, Checkpoint.withTime A (phase P), ?_, fun w => by
    rw [Checkpoint.withTime_output]; exact hAsafe w⟩
  have hlog_nn : 0 ≤ Real.log (H + 1 : ℝ) / Real.log r :=
    div_nonneg (Real.log_nonneg (by linarith)) hlr.le
  have hG_lt : (G : ℝ) < Real.log (H + 1 : ℝ) / Real.log r + 1 := Nat.ceil_lt_add_one hlog_nn
  have h4G : ((4 * G + 1 : ℕ) : ℝ) ≤ (4 * (1 + 1 / Real.log r) + 1) * (Real.log (H + 1 : ℝ) + 1) := by
    push_cast
    have hlog_ge0 : 0 ≤ Real.log (H + 1 : ℝ) := Real.log_nonneg (by linarith)
    have hdiv_eq : Real.log (H + 1 : ℝ) / Real.log r = (1 / Real.log r) * Real.log (H + 1 : ℝ) := by
      rw [div_eq_mul_inv, mul_comm, one_div]
    rw [hdiv_eq] at hG_lt
    have hinv_nn : 0 ≤ 1 / Real.log r := div_nonneg zero_le_one hlr.le
    nlinarith [hinv_nn, hlog_ge0, hG_lt]
  calc
    (K_st : ℝ) ≤ S_const * ((4 * G : ℕ) + 1 : ℝ) := by simpa using hKbud
    _ ≤ S_const * ((4 * (1 + 1 / Real.log r) + 1) * (Real.log (H + 1 : ℝ) + 1)) :=
      mul_le_mul_of_nonneg_left (by simpa using h4G) hS_const_pos.le
    _ = _ := by ring

end SparseEventUpper
end KernelFamily

end
end GeneralKernel
