import Terminal
import CausalCore
import RCMinimax
import RCFull
import Mathlib

/-!
# Exponential relaxation filters on bounded real-valued input streams

Moves from binary inputs `{0, 1}` to unit-interval inputs `u_t ∈ [0, 1]`.
The intrinsic error floor and sliding-window minimax curve remain unchanged,
finite-state sliding windows over uniform scalar quantizers realize the upper bound,
and yet even one-shot offline / clocked memory jumps exponentially from `Θ(log log(1/δ))`
to `Ω(log(1/δ))` (and `Ω(1/δ)` at a tied peak).
-/

namespace BoundedReal
open RC Checkpoint

noncomputable section

def rcRealUpdate (a x u : ℝ) : ℝ := a * x + (1 - a) * u

def rcRealEval (a : ℝ) (w : List ℝ) : ℝ := w.foldl (rcRealUpdate a) 0

def recentReal (w : List ℝ) (j : ℕ) : ℝ := w.reverse[j]?.getD 0

def UnitStream (w : List ℝ) : Prop := ∀ u ∈ w, u ∈ Set.Icc (0 : ℝ) 1

def RealValid (l h e : ℝ) (w : List ℝ) (y : ℝ) : Prop :=
  ∀ a ∈ Set.Icc l h, |rcRealEval a w - y| ≤ e

def RealTimedOffline (l h δ : ℝ) (K k : ℕ) : Prop :=
  ∃ (enc : List ℝ → Fin K) (dec : ℕ → Fin K → ℝ),
    ∀ w, UnitStream w → RealValid l h ((h ^ k - l ^ k) / 2 + δ) w (dec w.length (enc w))

@[simp] theorem rcRealEval_nil (a : ℝ) : rcRealEval a [] = 0 := rfl

@[simp] theorem rcRealEval_snoc (a : ℝ) (w : List ℝ) (u : ℝ) :
    rcRealEval a (w ++ [u]) = rcRealUpdate a (rcRealEval a w) u := by
  simp [rcRealEval]

@[simp] theorem rcRealEval_singleton (a u : ℝ) :
    rcRealEval a [u] = (1 - a) * u := by
  simp [rcRealEval, rcRealUpdate]

theorem rcRealEval_append (a : ℝ) (v w : List ℝ) :
    rcRealEval a (v ++ w) = rcRealEval a w + a ^ w.length * rcRealEval a v := by
  induction w using List.reverseRecOn with
  | nil => simp
  | append_singleton w u ih =>
    rw [← List.append_assoc, rcRealEval_snoc, ih, rcRealEval_snoc]
    simp [rcRealUpdate, pow_succ]
    ring

@[simp] theorem rcRealEval_replicate (a : ℝ) (n : ℕ) (u : ℝ) :
    rcRealEval a (List.replicate n u) = u * (1 - a ^ n) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ', rcRealEval_snoc, ih, rcRealUpdate, pow_succ]
    ring

theorem rcRealEval_bool (a : ℝ) (w : List Bool) :
    rcRealEval a (w.map RCFull.bit) = RCFull.rcEval a w := by
  induction w using List.reverseRecOn with
  | nil => simp [rcRealEval, RCFull.rcEval]
  | append_singleton w b ih =>
    rw [List.map_append, List.map_singleton, rcRealEval_snoc, RCFull.rcEval_snoc, ih]
    rfl

theorem unitStream_bool (w : List Bool) : UnitStream (w.map RCFull.bit) := by
  intro u hu
  rw [List.mem_map] at hu
  rcases hu with ⟨b, _, rfl⟩
  cases b <;> simp [RCFull.bit]

theorem unitStream_append {v w : List ℝ} (hv : UnitStream v) (hw : UnitStream w) :
    UnitStream (v ++ w) := by
  intro u hu
  rcases List.mem_append.mp hu with h | h
  · exact hv u h
  · exact hw u h

theorem unitStream_replicate {n : ℕ} {u : ℝ} (hu : u ∈ Set.Icc (0 : ℝ) 1) :
    UnitStream (List.replicate n u) := by
  intro x hx
  rw [List.eq_of_mem_replicate hx]
  exact hu

theorem recentReal_bounds {w : List ℝ} (hw : UnitStream w) (j : ℕ) :
    recentReal w j ∈ Set.Icc (0 : ℝ) 1 := by
  unfold recentReal
  cases h : w.reverse[j]? with
  | none => simp
  | some u =>
    have hm : u ∈ w := List.mem_reverse.mp (List.mem_of_getElem? h)
    simpa using hw u hm

theorem rcRealEval_bounds {a : ℝ} (ha : a ∈ Set.Icc (0 : ℝ) 1) {w : List ℝ} (hw : UnitStream w) :
    rcRealEval a w ∈ Set.Icc (0 : ℝ) 1 := by
  induction w using List.reverseRecOn with
  | nil => simp
  | append_singleton w u ih =>
    have hw' : UnitStream w := fun x hx => hw x (List.mem_append_left _ hx)
    have hu : u ∈ Set.Icc (0 : ℝ) 1 := hw u (by simp)
    obtain ⟨ih1, ih2⟩ := ih hw'
    rw [rcRealEval_snoc, rcRealUpdate]
    constructor
    · nlinarith [ha.1, ha.2, hu.1]
    · nlinarith [ha.1, ha.2, hu.2]

theorem rcRealEval_sum (a : ℝ) (w : List ℝ) :
    rcRealEval a w = ∑ j ∈ Finset.range w.length, tap a j * recentReal w j := by
  induction w using List.reverseRecOn with
  | nil => simp
  | append_singleton w u ih =>
    simp only [rcRealEval_snoc, List.length_append, List.length_singleton,
      Finset.sum_range_succ', recentReal, List.reverse_append, List.reverse_singleton,
      List.singleton_append, List.getElem?_cons_succ, List.getElem?_cons_zero, Option.getD_some]
    rw [rcRealUpdate, ih, Finset.mul_sum]
    have hsum :
        (∑ j ∈ Finset.range w.length, tap a (j + 1) * (w.reverse[j]?.getD 0)) =
        ∑ j ∈ Finset.range w.length, a * (tap a j * recentReal w j) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      unfold recentReal tap
      rw [pow_succ]
      ring
    rw [hsum]
    simp only [tap, pow_zero, mul_one]

private theorem extend_real_sum (a : ℝ) (w : List ℝ) {n : ℕ} (hn : w.length ≤ n) :
    ∑ j ∈ Finset.range n, tap a j * recentReal w j = rcRealEval a w := by
  rw [rcRealEval_sum]
  symm
  apply Finset.sum_subset (Finset.range_mono hn)
  intro j _ hj
  have out : w.reverse.length ≤ j := by
    simpa using Nat.le_of_not_gt (Finset.mem_range.not.mp hj)
  simp [recentReal, List.getElem?_eq_none out]

/-- The intrinsic feasible output diameter over `[0, 1]`-valued streams equals `h^k - l^k`. -/
theorem rcRealEval_diameter {l h : ℝ} (hl : 0 < l) (_lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) {w : List ℝ} (hw : UnitStream w)
    {a b : ℝ} (ha : a ∈ Set.Icc l h) (hb : b ∈ Set.Icc l h) :
    |rcRealEval b w - rcRealEval a w| ≤ h ^ k - l ^ k := by
  have ordered {x y : ℝ} (hx : x ∈ Set.Icc l h) (hy : y ∈ Set.Icc l h) (xy : x ≤ y) :
      |rcRealEval y w - rcRealEval x w| ≤ h ^ k - l ^ k := by
    let uPlus : ℕ → Bool := fun j => decide (tap x j ≤ tap y j)
    let uMinus : ℕ → Bool := fun j => decide (tap y j ≤ tap x j)
    have term_pos (j : ℕ) :
        (tap y j - tap x j) * recentReal w j ≤ if uPlus j then tap y j - tap x j else 0 := by
      have hr := recentReal_bounds hw j
      by_cases hcmp : tap x j ≤ tap y j
      · simp only [uPlus, decide_eq_true_eq, hcmp, ↓reduceIte]
        exact mul_le_of_le_one_right (sub_nonneg.mpr hcmp) hr.2
      · simp only [uPlus, decide_eq_true_eq, hcmp, ↓reduceIte]
        exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (le_of_not_ge hcmp)) hr.1
    have term_neg (j : ℕ) :
        (tap x j - tap y j) * recentReal w j ≤ if uMinus j then tap x j - tap y j else 0 := by
      have hr := recentReal_bounds hw j
      by_cases hcmp : tap y j ≤ tap x j
      · simp only [uMinus, decide_eq_true_eq, hcmp, ↓reduceIte]
        exact mul_le_of_le_one_right (sub_nonneg.mpr hcmp) hr.2
      · simp only [uMinus, decide_eq_true_eq, hcmp, ↓reduceIte]
        exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (le_of_not_ge hcmp)) hr.1
    have volt_diff (u : ℕ → Bool) :
        (∑ j ∈ Finset.range w.length, if u j then tap y j - tap x j else 0) =
          voltage y w.length u - voltage x w.length u := by
      unfold voltage
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro j _
      cases u j <;> simp
    have up : rcRealEval y w - rcRealEval x w ≤ h ^ k - l ^ k := by
      rw [rcRealEval_sum y w, rcRealEval_sum x w, ← Finset.sum_sub_distrib]
      have hsum : ∑ j ∈ Finset.range w.length, (tap y j * recentReal w j - tap x j * recentReal w j) ≤
          ∑ j ∈ Finset.range w.length, (if uPlus j then tap y j - tap x j else 0) := by
        refine Finset.sum_le_sum fun j _ => ?_
        calc
          tap y j * recentReal w j - tap x j * recentReal w j
              = (tap y j - tap x j) * recentReal w j := by ring
          _ ≤ if uPlus j then tap y j - tap x j else 0 := term_pos j
      rw [volt_diff uPlus] at hsum
      have hcap := (abs_le.mp (pair_bound hl hx.1 xy hy.2 hh pk.2 w.length uPlus)).2
      linarith
    have dn : rcRealEval x w - rcRealEval y w ≤ h ^ k - l ^ k := by
      rw [rcRealEval_sum x w, rcRealEval_sum y w, ← Finset.sum_sub_distrib]
      have hsum : ∑ j ∈ Finset.range w.length, (tap x j * recentReal w j - tap y j * recentReal w j) ≤
          ∑ j ∈ Finset.range w.length, (if uMinus j then tap x j - tap y j else 0) := by
        refine Finset.sum_le_sum fun j _ => ?_
        calc
          tap x j * recentReal w j - tap y j * recentReal w j
              = (tap x j - tap y j) * recentReal w j := by ring
          _ ≤ if uMinus j then tap x j - tap y j else 0 := term_neg j
      have hvolt : (∑ j ∈ Finset.range w.length, if uMinus j then tap x j - tap y j else 0) =
          -(voltage y w.length uMinus - voltage x w.length uMinus) := by
        rw [← volt_diff uMinus, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        cases uMinus j <;> simp
      rw [hvolt] at hsum
      have hcap := (abs_le.mp (pair_bound hl hx.1 xy hy.2 hh pk.2 w.length uMinus)).1
      linarith
    exact abs_le.mpr ⟨by linarith, up⟩
  rcases le_total a b with ab | ba
  · exact ordered ha hb ab
  · rw [abs_sub_comm]
    exact ordered hb ha ba

def realWindow (m : ℕ) (w : List ℝ) (j : ℕ) : ℝ :=
  if j < m then recentReal w j else 0

def realAffine (l h : ℝ) (m : ℕ) (_ : ℕ) (u : ℕ → ℝ) : ℝ :=
  (∑ j ∈ Finset.range m, RCFull.common l h j * u j) + RCFull.width l h m / 2

theorem real_affine_safe {l h : ℝ} (hl : 0 < l) (hh : h < 1) (m : ℕ)
    {w : List ℝ} (hw : UnitStream w) :
    RealValid l h (RCFull.width l h m / 2) w (realAffine l h m w.length (realWindow m w)) := by
  intro a ha
  let n := max m w.length
  let u := recentReal w
  have ha0 : 0 ≤ a := hl.le.trans ha.1
  have ha1 : a ≤ 1 := ha.2.trans hh.le
  have pos (j : ℕ) : 0 ≤ tap a j := mul_nonneg (by linarith) (pow_nonneg ha0 j)
  have env (j : ℕ) := common_tap hl.le ha.1 ha.2 j
  have u_bnd (j : ℕ) : u j ∈ Set.Icc (0 : ℝ) 1 := recentReal_bounds hw j
  have cmp_pos :
      (∑ j ∈ Finset.range m, RCFull.common l h j * u j) ≤
      ∑ j ∈ Finset.range n, tap a j * u j := by
    refine le_trans (Finset.sum_le_sum (g := fun j => tap a j * u j) fun j _ => ?_) ?_
    · exact mul_le_mul_of_nonneg_right (env j) (u_bnd j).1
    · refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.le_max_left ..)) ?_
      intro j _ _
      exact mul_nonneg (pos j) (u_bnd j).1
  have cmp_neg :
      (∑ j ∈ Finset.range m, RCFull.common l h j * (1 - u j)) ≤
      ∑ j ∈ Finset.range n, tap a j * (1 - u j) := by
    refine le_trans (Finset.sum_le_sum (g := fun j => tap a j * (1 - u j)) fun j _ => ?_) ?_
    · exact mul_le_mul_of_nonneg_right (env j) (sub_nonneg.mpr (u_bnd j).2)
    · refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.le_max_left ..)) ?_
      intro j _ _
      exact mul_nonneg (pos j) (sub_nonneg.mpr (u_bnd j).2)
  have eq_eval : ∑ j ∈ Finset.range n, tap a j * u j = rcRealEval a w :=
    extend_real_sum a w (Nat.le_max_right m w.length)
  have total := ones a n
  simp only [voltage, ite_true] at total
  have sum_neg_f :
      (∑ j ∈ Finset.range n, tap a j * (1 - u j)) =
      (1 - a ^ n) - rcRealEval a w := by
    have hsub : (∑ j ∈ Finset.range n, tap a j * (1 - u j)) =
        (∑ j ∈ Finset.range n, tap a j) - ∑ j ∈ Finset.range n, tap a j * u j := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsub, total, eq_eval]
  have sum_neg_c :
      (∑ j ∈ Finset.range m, RCFull.common l h j * (1 - u j)) =
      (1 - RCFull.width l h m) - ∑ j ∈ Finset.range m, RCFull.common l h j * u j := by
    have hsub : (∑ j ∈ Finset.range m, RCFull.common l h j * (1 - u j)) =
        (∑ j ∈ Finset.range m, RCFull.common l h j) -
        ∑ j ∈ Finset.range m, RCFull.common l h j * u j := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    unfold RCFull.width
    linarith
  have hmask :
      (∑ j ∈ Finset.range m, RCFull.common l h j * realWindow m w j) =
      ∑ j ∈ Finset.range m, RCFull.common l h j * u j := by
    refine Finset.sum_congr rfl fun j hj => ?_
    simp [realWindow, Finset.mem_range.mp hj, u]
  unfold realAffine
  rw [hmask]
  have han : 0 ≤ a ^ n := pow_nonneg ha0 n
  have _ := ha1
  rw [sum_neg_c, sum_neg_f] at cmp_neg
  rw [eq_eval] at cmp_pos
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem real_sliding_window_minimax {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) (m : ℕ) (e : ℝ) :
    (∃ d : ℕ → (ℕ → ℝ) → ℝ,
      ∀ w, UnitStream w → RealValid l h e w (d w.length (realWindow m w))) ↔
    (if m ≤ k then h ^ m else h ^ k - l ^ k + l ^ m) / 2 ≤ e := by
  constructor
  · rintro ⟨d, safe⟩
    let dBin : ℕ → (ℕ → Bool) → ℝ := fun t u => d t (fun j => RCFull.bit (u j))
    refine (RCFull.sliding_window_minimax hl lh hh pk m e).mp ⟨dBin, fun w a ha => ?_⟩
    have hwin : realWindow m (w.map RCFull.bit) = fun j => RCFull.bit (RCFull.window m w j) := by
      funext j
      simp only [realWindow, recentReal, RCFull.window, Checkpoint.window, RCFull.recentFirst, Checkpoint.recentFirst]
      by_cases hj : j < m
      · simp only [hj, ↓reduceIte, decide_true, Bool.true_and, ← List.map_reverse]
        rw [List.getElem?_map]
        cases h : w.reverse[j]? <;> simp [RCFull.bit]
      · simp [hj, RCFull.bit]
    have hacc := safe (w.map RCFull.bit) (unitStream_bool w) a ha
    rw [rcRealEval_bool, List.length_map, hwin] at hacc
    exact hacc
  · intro he
    rw [← RCFull.width_formula hl lh hh pk m] at he
    exact ⟨realAffine l h m, fun w hw a ha => (real_affine_safe hl hh m hw a ha).trans he⟩

/-- Index of uniform `Q`-level scalar quantizer on `[0, 1]`. -/
def quantIdx (Q : ℕ) (hQ : 0 < Q) (u : ℝ) : Fin Q :=
  ⟨min (Q - 1) ⌊(Q : ℝ) * u⌋₊, by omega⟩

/-- Midpoint reconstruction of bin `q : Fin Q`. -/
def quantDecode (Q : ℕ) (q : Fin Q) : ℝ :=
  ((q.val : ℝ) + 1 / 2) / (Q : ℝ)

theorem quant_error {Q : ℕ} (hQ : 0 < Q) {u : ℝ} (hu : u ∈ Set.Icc (0 : ℝ) 1) :
    |quantDecode Q (quantIdx Q hQ u) - u| ≤ 1 / (2 * (Q : ℝ)) := by
  have hQr : (0 : ℝ) < Q := by exact_mod_cast hQ
  have hQu0 : 0 ≤ (Q : ℝ) * u := mul_nonneg hQr.le hu.1
  have hQu1 : (Q : ℝ) * u ≤ Q := by nlinarith [hu.2]
  unfold quantDecode quantIdx
  dsimp only
  by_cases hlt : ⌊(Q : ℝ) * u⌋₊ < Q
  · have hmin : min (Q - 1) ⌊(Q : ℝ) * u⌋₊ = ⌊(Q : ℝ) * u⌋₊ := min_eq_right (by omega)
    rw [hmin]
    have hfl : (⌊(Q : ℝ) * u⌋₊ : ℝ) ≤ (Q : ℝ) * u := Nat.floor_le hQu0
    have hfu : (Q : ℝ) * u < (⌊(Q : ℝ) * u⌋₊ : ℝ) + 1 := Nat.lt_floor_add_one _
    have hdiff : ((⌊(Q : ℝ) * u⌋₊ : ℝ) + 1 / 2) / (Q : ℝ) - u =
        (((⌊(Q : ℝ) * u⌋₊ : ℝ) + 1 / 2) - (Q : ℝ) * u) / (Q : ℝ) := by
      field_simp [hQr.ne']
    rw [hdiff, abs_div, abs_of_pos hQr]
    have habs : |((⌊(Q : ℝ) * u⌋₊ : ℝ) + 1 / 2) - (Q : ℝ) * u| ≤ 1 / 2 :=
      abs_le.mpr ⟨by linarith, by linarith⟩
    calc
      |((⌊(Q : ℝ) * u⌋₊ : ℝ) + 1 / 2) - (Q : ℝ) * u| / (Q : ℝ)
          ≤ (1 / 2) / (Q : ℝ) := div_le_div_of_nonneg_right habs hQr.le
      _ = 1 / (2 * (Q : ℝ)) := by ring
  · have hge : Q ≤ ⌊(Q : ℝ) * u⌋₊ := Nat.le_of_not_lt hlt
    have hfl : (Q : ℝ) ≤ (Q : ℝ) * u :=
      le_trans (by exact_mod_cast hge) (Nat.floor_le hQu0)
    have hu1 : u = 1 := le_antisymm hu.2 (by nlinarith)
    subst hu1
    have hmin : min (Q - 1) ⌊(Q : ℝ) * 1⌋₊ = Q - 1 := min_eq_left (by omega)
    rw [hmin]
    have hQ1 : ((Q - 1 : ℕ) : ℝ) = (Q : ℝ) - 1 := by
      have : 1 ≤ Q := hQ
      rw [Nat.cast_sub this, Nat.cast_one]
    rw [hQ1]
    have heq : (((Q : ℝ) - 1 + 1 / 2) / (Q : ℝ) - 1) = -(1 / (2 * (Q : ℝ))) := by
      field_simp [hQr.ne']
      ring
    rw [heq, abs_neg, abs_of_pos (by positivity)]

theorem quant_error_clean {Q : ℕ} (hQ : 0 < Q) {u : ℝ} (hu : u ∈ Set.Icc (0 : ℝ) 1) :
    |quantDecode Q (quantIdx Q hQ u) - u| ≤ 1 / (2 * (Q : ℝ)) :=
  quant_error hQ hu

def quantizedWindowMachine (l h : ℝ) (m Q : ℕ) (hQ : 0 < Q) :
    Autonomous (Fin m → Fin Q) ℝ ℝ where
  start := fun _ => quantIdx Q hQ 0
  step _ f u := fun j => if h0 : j.val = 0 then quantIdx Q hQ u else f ⟨j.val - 1, by omega⟩
  read _ f := realAffine l h m 0 (fun j => if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0)

theorem quantized_window_run {l h : ℝ} (m Q : ℕ) (hQ : 0 < Q) (w : List ℝ)
    (j : Fin m) :
    run (quantizedWindowMachine l h m Q hQ) (fun _ => ()) 0
      (quantizedWindowMachine l h m Q hQ).start w j =
    quantIdx Q hQ (recentReal w j.val) := by
  induction w using List.reverseRecOn generalizing j with
  | nil => simp [quantizedWindowMachine, run, recentReal]
  | append_singleton w u ih =>
    rw [RCFull.run_append]
    simp only [quantizedWindowMachine, run]
    rcases j with ⟨jv, hj⟩
    cases jv with
    | zero => simp [recentReal]
    | succ k =>
      have ih' := ih ⟨k, by omega⟩
      dsimp only [quantizedWindowMachine] at ih'
      simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceDIte, Nat.add_sub_cancel]
      simpa [recentReal] using ih'

theorem real_quantized_window_safe {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k m Q : ℕ} (pk : RCFull.Peak l h k) (hQ : 0 < Q) (hm : k ≤ m)
    (htail : l ^ m ≤ δ) (hquant : 1 / (Q : ℝ) ≤ δ) :
    ∀ w, UnitStream w →
      RealValid l h ((h ^ k - l ^ k) / 2 + δ) w
        (output (quantizedWindowMachine l h m Q hQ) (fun _ => ()) w) := by
  intro w hw a ha
  let f := run (quantizedWindowMachine l h m Q hQ) (fun _ => ()) 0
    (quantizedWindowMachine l h m Q hQ).start w
  have haff := real_affine_safe hl hh m hw a ha
  have hw_le : RCFull.width l h m ≤ h ^ k - l ^ k + l ^ m := by
    rw [RCFull.width_formula hl lh hh pk m]
    by_cases mk : m ≤ k
    · have : m = k := by omega
      subst m
      simp
    · rw [ite_eq_right mk]
  have haff' : |rcRealEval a w - realAffine l h m w.length (realWindow m w)| ≤
      (h ^ k - l ^ k + l ^ m) / 2 :=
    haff.trans (by linarith)
  have hread :
      output (quantizedWindowMachine l h m Q hQ) (fun _ => ()) w =
      realAffine l h m 0 (fun j => if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0) := rfl
  have hdec :
      |output (quantizedWindowMachine l h m Q hQ) (fun _ => ()) w -
        realAffine l h m w.length (realWindow m w)| ≤ 1 / (2 * (Q : ℝ)) := by
    rw [hread]
    unfold realAffine
    have hdiff :
        (∑ j ∈ Finset.range m,
            RCFull.common l h j * (if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0)) +
          RCFull.width l h m / 2 -
        ((∑ j ∈ Finset.range m, RCFull.common l h j * realWindow m w j) +
          RCFull.width l h m / 2) =
        ∑ j ∈ Finset.range m, RCFull.common l h j *
          ((if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0) - realWindow m w j) := by
      have hc : (∑ j ∈ Finset.range m,
          RCFull.common l h j * ((if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0) - realWindow m w j)) =
          (∑ j ∈ Finset.range m,
            RCFull.common l h j * (if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0)) -
          ∑ j ∈ Finset.range m, RCFull.common l h j * realWindow m w j := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
      linarith
    rw [hdiff]
    have hterm :
        |∑ j ∈ Finset.range m, RCFull.common l h j *
          ((if hj : j < m then quantDecode Q (f ⟨j, hj⟩) else 0) - realWindow m w j)| ≤
        ∑ j ∈ Finset.range m, RCFull.common l h j * (1 / (2 * (Q : ℝ))) := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j hj => ?_)
      have hj' : j < m := Finset.mem_range.mp hj
      have hc0 : 0 ≤ RCFull.common l h j := by
        exact le_min (mul_nonneg (by linarith) (pow_nonneg hl.le j))
          (mul_nonneg (by linarith) (pow_nonneg (hl.trans lh).le j))
      rw [abs_mul, abs_of_nonneg hc0]
      refine mul_le_mul_of_nonneg_left ?_ hc0
      simp only [hj', ↓reduceDIte, realWindow]
      have hrun : f ⟨j, hj'⟩ = quantIdx Q hQ (recentReal w j) :=
        quantized_window_run m Q hQ w ⟨j, hj'⟩
      rw [hrun]
      exact quant_error hQ (recentReal_bounds hw j)
    refine hterm.trans ?_
    rw [← Finset.sum_mul]
    have hsum1 : ∑ j ∈ Finset.range m, RCFull.common l h j ≤ 1 := by
      refine le_trans (Finset.sum_le_sum fun j _ =>
        common_tap hl.le le_rfl lh.le j) ?_
      have := ones l m
      simp only [voltage, ite_true] at this
      rw [this]
      linarith [pow_nonneg hl.le m]
    exact mul_le_of_le_one_left (by positivity) hsum1
  have hq : 1 / (2 * (Q : ℝ)) ≤ δ / 2 := by
    have hQr : (0 : ℝ) < Q := by exact_mod_cast hQ
    have h1 : 1 / (2 * (Q : ℝ)) = (1 / (Q : ℝ)) / 2 := by ring
    linarith
  have h2 : |rcRealEval a w - output (quantizedWindowMachine l h m Q hQ) (fun _ => ()) w| ≤
      |rcRealEval a w - realAffine l h m w.length (realWindow m w)| +
      |output (quantizedWindowMachine l h m Q hQ) (fun _ => ()) w -
        realAffine l h m w.length (realWindow m w)| := by
    rw [abs_sub_comm (output ..)]
    exact abs_sub_le _ _ _
  linarith [haff', hdec, htail, hq, h2]

/-- On bounded real inputs `[0, 1]`, even timed offline / clocked state complexity
jumps exponentially from `Θ(log log(1/δ))` to `Ω(log(1/δ))`:
`1 + (h - l)/(2δ) ≤ ((1 - l)/(1 - h))^K`. -/
theorem real_offline_log_lower {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k K : ℕ} (pk : RCFull.Peak l h k) (hδ : 0 < δ)
    (off : RealTimedOffline l h δ K k) :
    1 + (h - l) / (2 * δ) ≤ ((1 - l) / (1 - h)) ^ K := by
  rcases off with ⟨enc, dec, good⟩
  by_cases hK : K = 0
  · subst hK
    exact False.elim (enc []).elim0
  have hKp : 0 < K := Nat.pos_of_ne_zero hK
  by_contra! bad
  let ρ : ℝ := (1 - l) / (1 - h)
  have h1h : 0 < 1 - h := sub_pos.mpr hh
  have hρ1 : 1 < ρ := (one_lt_div h1h).mpr (by linarith)
  have hρK : 1 < ρ ^ K := one_lt_pow₀ hρ1 hK
  have hsub : 0 < ρ ^ K - 1 := sub_pos.mpr hρK
  have hmul : (2 * δ) * (ρ ^ K - 1) < h - l := by
    have hlt : ρ ^ K - 1 < (h - l) / (2 * δ) := by linarith
    have h2 : (ρ ^ K - 1) * (2 * δ) < h - l := (lt_div_iff₀ (show (0 : ℝ) < 2 * δ by positivity)).mp hlt
    linarith
  let gap : ℝ := h - l - (2 * δ) * (ρ ^ K - 1)
  have hgap : 0 < gap := sub_pos.mpr hmul
  let η : ℝ := gap / (2 * (ρ ^ K - 1))
  have hη : 0 < η := by positivity
  have hηeq : (2 * δ + 2 * η) * (ρ ^ K - 1) = h - l := by
    dsimp only [η, gap]
    field_simp [hsub.ne']
    ring
  let α : ℕ → ℝ := fun i => ((2 * δ + 2 * η) / (h - l)) * (ρ ^ i - 1)
  have hα_mem {i : ℕ} (hi : i ≤ K) : α i ∈ Set.Icc (0 : ℝ) 1 := by
    dsimp only [α]
    constructor
    · refine mul_nonneg (div_nonneg (by positivity) (sub_pos.mpr lh).le) ?_
      exact sub_nonneg.mpr (one_le_pow₀ hρ1.le)
    · have hpow : ρ ^ i - 1 ≤ ρ ^ K - 1 :=
        sub_le_sub_right (pow_le_pow_right₀ hρ1.le hi) 1
      calc
        ((2 * δ + 2 * η) / (h - l)) * (ρ ^ i - 1)
            ≤ ((2 * δ + 2 * η) / (h - l)) * (ρ ^ K - 1) :=
          mul_le_mul_of_nonneg_left hpow (div_nonneg (by positivity) (sub_pos.mpr lh).le)
        _ = ((2 * δ + 2 * η) * (ρ ^ K - 1)) / (h - l) := by ring
        _ = (h - l) / (h - l) := by rw [hηeq]
        _ = 1 := div_self (sub_ne_zero.mpr lh.ne')
  have hα_step (i : ℕ) : (1 - h) * α (i + 1) - (1 - l) * α i = 2 * δ + 2 * η := by
    have hid : (1 - h) * (ρ ^ (i + 1) - 1) - (1 - l) * (ρ ^ i - 1) = h - l := by
      rw [pow_succ']
      dsimp only [ρ]
      field_simp [h1h.ne']
      ring
    calc
      (1 - h) * α (i + 1) - (1 - l) * α i
          = ((2 * δ + 2 * η) / (h - l)) * ((1 - h) * (ρ ^ (i + 1) - 1) - (1 - l) * (ρ ^ i - 1)) := by
            dsimp only [α]; ring
      _ = ((2 * δ + 2 * η) / (h - l)) * (h - l) := by rw [hid]
      _ = 2 * δ + 2 * η := div_mul_cancel₀ _ (sub_ne_zero.mpr lh.ne')
  obtain ⟨n, hn⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh).eventually_lt_const hη)
  let w : ℕ → List ℝ := fun i => List.replicate n 1 ++ List.replicate (k - 1) 0 ++ [α i]
  have hk1 : 1 ≤ k := pk.1
  have hlen (i : ℕ) : (w i).length = n + k := by
    simp only [w, List.length_append, List.length_replicate, List.length_singleton]
    omega
  have hunit {i : ℕ} (hi : i ≤ K) : UnitStream (w i) := by
    refine unitStream_append (unitStream_append (unitStream_replicate ⟨zero_le_one, le_rfl⟩)
      (unitStream_replicate ⟨le_rfl, zero_le_one⟩)) ?_
    intro x hx
    rw [List.mem_singleton] at hx
    exact hx ▸ hα_mem hi
  have heval (a : ℝ) (i : ℕ) : rcRealEval a (w i) = a ^ k - a ^ (n + k) + (1 - a) * α i := by
    have hassoc : w i = List.replicate n 1 ++ (List.replicate (k - 1) 0 ++ [α i]) := by
      simp [w, List.append_assoc]
    rw [hassoc, rcRealEval_append, rcRealEval_append, rcRealEval_replicate, rcRealEval_replicate]
    simp only [List.length_append, List.length_replicate, List.length_singleton,
      rcRealEval_singleton, zero_mul, pow_one]
    have hksub : k - 1 + 1 = k := Nat.sub_add_cancel hk1
    rw [hksub, pow_add]
    ring
  let s : Set (List ℝ) := {u | UnitStream u ∧ u.length = n + k}
  let e : ℝ := (h ^ k - l ^ k) / 2 + δ
  have hbdd : BddBelow ((fun u => rcRealEval l u + e) '' s) := by
    refine ⟨e, ?_⟩
    rintro _ ⟨u, hu, rfl⟩
    have hlo := (rcRealEval_bounds ⟨hl.le, (lh.trans hh).le⟩ hu.1).1
    linarith
  have hno := (Terminal.chain_criterion s (fun u => rcRealEval l u) (fun u => rcRealEval h u)
    K e hbdd).mp
  apply hno
  · refine ⟨dec (n + k), fun u hu => ⟨enc u, ?_⟩⟩
    have hvl := (abs_le.mp (good u hu.1 l ⟨le_rfl, lh.le⟩)).1
    have hvh := (abs_le.mp (good u hu.1 h ⟨lh.le, le_rfl⟩)).2
    rw [hu.2] at hvl hvh
    dsimp only [e]
    exact ⟨by linarith, by linarith⟩
  · refine ⟨w, fun i hi => ⟨hunit hi, hlen i⟩, fun i hi => ?_⟩
    rw [heval h (i + 1), heval l i]
    have hhnk : h ^ (n + k) < η := by
      refine lt_of_le_of_lt ?_ (hn n le_rfl)
      exact pow_le_pow_of_le_one (hl.trans lh).le hh.le (Nat.le_add_right n k)
    have hlnk : 0 ≤ l ^ (n + k) := pow_nonneg hl.le _
    have hdiff := hα_step i
    dsimp only [e]
    linarith

theorem real_offline_log_lower_log {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k K : ℕ} (pk : RCFull.Peak l h k) (hδ : 0 < δ)
    (off : RealTimedOffline l h δ K k) :
    Real.log (1 + (h - l) / (2 * δ)) / Real.log ((1 - l) / (1 - h)) ≤ (K : ℝ) := by
  have hbase := real_offline_log_lower hl lh hh pk hδ off
  have h1h : 0 < 1 - h := sub_pos.mpr hh
  have hρ1 : 1 < (1 - l) / (1 - h) := (one_lt_div h1h).mpr (by linarith)
  have hlogρ : 0 < Real.log ((1 - l) / (1 - h)) := Real.log_pos hρ1
  have harg : 0 < 1 + (h - l) / (2 * δ) := by positivity
  rw [div_le_iff₀ hlogρ]
  calc
    Real.log (1 + (h - l) / (2 * δ))
        ≤ Real.log (((1 - l) / (1 - h)) ^ K) :=
      Real.log_le_log harg hbase
    _ = (K : ℝ) * Real.log ((1 - l) / (1 - h)) := Real.log_pow _ _

/-- At a tied peak `h^k - l^k = h^(k+1) - l^(k+1)`, real inputs `[0, 1]` force
`Ω_{l,h}(1/δ)` states even for one-shot offline / clocked compression. -/
theorem real_tied_peak_linear_lower {l h δ : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k K : ℕ} (_pk : RCFull.Peak l h k) (htie : h ^ k - l ^ k = h ^ (k + 1) - l ^ (k + 1))
    (hδ : 0 < δ) (off : RealTimedOffline l h δ K k) :
    tap l k / (2 * δ) ≤ (K : ℝ) := by
  rcases off with ⟨enc, dec, good⟩
  by_cases hK : K = 0
  · subst hK
    exact False.elim (enc []).elim0
  have hKp : (0 : ℝ) < K := by exact_mod_cast Nat.pos_of_ne_zero hK
  have htap_eq : tap l k = tap h k := by
    unfold tap
    rw [pow_succ, pow_succ] at htie
    linarith
  let c : ℝ := tap l k
  have hc : 0 < c := mul_pos (by linarith) (pow_pos hl k)
  by_contra! bad
  have hmul : (K : ℝ) * (2 * δ) < c := (lt_div_iff₀ (by positivity)).mp bad
  let gap : ℝ := c - (K : ℝ) * (2 * δ)
  have hgap : 0 < gap := sub_pos.mpr hmul
  let η : ℝ := gap / (2 * (K : ℝ))
  have hη : 0 < η := by positivity
  have hKeq : (K : ℝ) * (2 * δ + 2 * η) = c := by
    dsimp only [η, gap]
    field_simp [hKp.ne']
    ring
  let α : ℕ → ℝ := fun i => (i : ℝ) * (2 * δ + 2 * η) / c
  have hα_mem {i : ℕ} (hi : i ≤ K) : α i ∈ Set.Icc (0 : ℝ) 1 := by
    dsimp only [α]
    constructor
    · positivity
    · rw [div_le_one hc]
      calc
        (i : ℝ) * (2 * δ + 2 * η) ≤ (K : ℝ) * (2 * δ + 2 * η) :=
          mul_le_mul_of_nonneg_right (by exact_mod_cast hi) (by positivity)
        _ = c := hKeq
  obtain ⟨n, hn⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (hl.trans lh).le hh).eventually_lt_const hη)
  let w : ℕ → List ℝ := fun i => List.replicate n 1 ++ [α i] ++ List.replicate k 0
  have hlen (i : ℕ) : (w i).length = n + 1 + k := by
    simp [w]; omega
  have hunit {i : ℕ} (hi : i ≤ K) : UnitStream (w i) := by
    refine unitStream_append (unitStream_append (unitStream_replicate ⟨zero_le_one, le_rfl⟩) ?_)
      (unitStream_replicate ⟨le_rfl, zero_le_one⟩)
    intro x hx
    rw [List.mem_singleton] at hx
    exact hx ▸ hα_mem hi
  have heval (a : ℝ) (i : ℕ) :
      rcRealEval a (w i) = a ^ (k + 1) - a ^ (n + k + 1) + tap a k * α i := by
    simp only [w]
    rw [rcRealEval_append, rcRealEval_replicate, rcRealEval_append, rcRealEval_replicate]
    simp only [List.length_replicate, List.length_singleton, rcRealEval_singleton, zero_mul, zero_add]
    unfold tap
    rw [pow_succ a k, pow_succ a (n + k), pow_add a n k, pow_one]
    ring
  let s : Set (List ℝ) := {u | UnitStream u ∧ u.length = n + 1 + k}
  let e : ℝ := (h ^ k - l ^ k) / 2 + δ
  have hbdd : BddBelow ((fun u => rcRealEval l u + e) '' s) := by
    refine ⟨e, ?_⟩
    rintro _ ⟨u, hu, rfl⟩
    have hlo := (rcRealEval_bounds ⟨hl.le, (lh.trans hh).le⟩ hu.1).1
    linarith
  have hno := (Terminal.chain_criterion s (fun u => rcRealEval l u) (fun u => rcRealEval h u)
    K e hbdd).mp
  apply hno
  · refine ⟨dec (n + 1 + k), fun u hu => ⟨enc u, ?_⟩⟩
    have hvl := (abs_le.mp (good u hu.1 l ⟨le_rfl, lh.le⟩)).1
    have hvh := (abs_le.mp (good u hu.1 h ⟨lh.le, le_rfl⟩)).2
    rw [hu.2] at hvl hvh
    dsimp only [e]
    exact ⟨by linarith, by linarith⟩
  · refine ⟨w, fun i hi => ⟨hunit hi, hlen i⟩, fun i _ => ?_⟩
    rw [heval h (i + 1), heval l i, ← htap_eq]
    have hstep : c * α (i + 1) - c * α i = 2 * δ + 2 * η := by
      dsimp only [α]
      push_cast
      field_simp [hc.ne']
      ring
    have hhn : h ^ (n + k + 1) < η := by
      refine lt_of_le_of_lt ?_ (hn n le_rfl)
      exact pow_le_pow_of_le_one (hl.trans lh).le hh.le (by omega)
    have hln : 0 ≤ l ^ (n + k + 1) := pow_nonneg hl.le _
    dsimp only [e, c] at hstep ⊢
    linarith

#print axioms rcRealEval_diameter
#print axioms real_sliding_window_minimax
#print axioms real_quantized_window_safe
#print axioms real_offline_log_lower
#print axioms real_offline_log_lower_log
#print axioms real_tied_peak_linear_lower

end
end BoundedReal
