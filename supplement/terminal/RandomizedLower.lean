import CausalCore
import Terminal
import RCFull
import PowerLawFilter
import BoundedRealInput
import RandomizedCheckpoint

/-!
# Randomized lower bounds, Las Vegas collapse, and adaptive stopping failure

Formalizes four converse results complementing `RandomizedCheckpoint`:
1. `randomized_chain_lower` & `randomized_offline_chain_lower`: Universal disjoint-chain
   lower bounds `(1 - η) * m ≤ K` for discrete randomized machines (even with
   randomized readouts) and randomized one-shot offline compressors.
2. `rc_randomized_clocked_lower` & `rc_randomized_autonomous_lower`: Tight randomized
   lower bound `(1 - η) * L(δ) ≤ c * K` matching `rc_randomized_autonomous_upper` in `δ`,
   plus `powerlaw_randomized_offline_lower` (`(1 - η) * Ω_{a,b}(log log (1/δ)) ≤ K`).
3. `las_vegas_determinize`: Zero-error (`η = 0`) randomized machines determinize onto
   the exact same `Fin K` state space, restoring every deterministic lower bound
   (`las_vegas_rc_autonomous_lower`, `las_vegas_powerlaw_narrow_lower`).
4. `morris_adaptive_stopping_collapse`: Against an adaptive stopping adversary that
   haltingly stops on the first `ε`-relative violation, a Morris counter's survival
   probability decays below any `γ > 0`, driving stopping failure probability to `1`.
-/

namespace RandomizedLower
noncomputable section
open Classical

/-! ## Generalized randomized machines with readout randomness and offline compressors -/

structure GenRandMachine (C S R U Y : Type) [Fintype S] [Fintype R] where
  init : S → ℝ
  init_nonneg : ∀ s, 0 ≤ init s
  init_sum : ∑ s : S, init s = 1
  step : C → S → U → S → ℝ
  step_nonneg : ∀ c s u s', 0 ≤ step c s u s'
  step_sum : ∀ c s u, ∑ s' : S, step c s u s' = 1
  coin : R → ℝ
  coin_nonneg : ∀ r, 0 ≤ coin r
  coin_sum : ∑ r : R, coin r = 1
  read : C → S → R → Y

abbrev GenRandAutonomous (S R U Y : Type) [Fintype S] [Fintype R] :=
  GenRandMachine Unit S R U Y

abbrev GenRandPeriodic (P : ℕ) (S R U Y : Type) [Fintype S] [Fintype R] :=
  GenRandMachine (Fin P) S R U Y

abbrev GenRandClocked (S R U Y : Type) [Fintype S] [Fintype R] :=
  GenRandMachine ℕ S R U Y

def genAdvanceDist {C S R U Y : Type} [Fintype S] [Fintype R] (A : GenRandMachine C S R U Y)
    (c : C) (u : U) (μ : S → ℝ) (s' : S) : ℝ :=
  ∑ s : S, μ s * A.step c s u s'

def genRunDist {C S R U Y : Type} [Fintype S] [Fintype R] (A : GenRandMachine C S R U Y)
    (clock : ℕ → C) : ℕ → (S → ℝ) → List U → S → ℝ
  | _, μ, [] => μ
  | t, μ, u :: us => genRunDist A clock (t + 1) (genAdvanceDist A (clock t) u μ) us

theorem genAdvanceDist_nonneg {C S R U Y : Type} [Fintype S] [Fintype R]
    (A : GenRandMachine C S R U Y) (c : C) (u : U) {μ : S → ℝ}
    (hμ : ∀ s, 0 ≤ μ s) (s' : S) :
    0 ≤ genAdvanceDist A c u μ s' :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hμ s) (A.step_nonneg c s u s')

theorem genAdvanceDist_sum {C S R U Y : Type} [Fintype S] [Fintype R]
    (A : GenRandMachine C S R U Y) (c : C) (u : U) {μ : S → ℝ}
    (hsum : ∑ s : S, μ s = 1) :
    ∑ s' : S, genAdvanceDist A c u μ s' = 1 := by
  unfold genAdvanceDist
  rw [Finset.sum_comm]
  calc
    ∑ s : S, ∑ s' : S, μ s * A.step c s u s'
        = ∑ s : S, μ s * ∑ s' : S, A.step c s u s' := by
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [← Finset.mul_sum]
    _ = ∑ s : S, μ s * 1 := by
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [A.step_sum]
    _ = 1 := by simpa using hsum

theorem genRunDist_nonneg {C S R U Y : Type} [Fintype S] [Fintype R]
    (A : GenRandMachine C S R U Y) (clock : ℕ → C) (t : ℕ) {μ : S → ℝ}
    (hμ : ∀ s, 0 ≤ μ s) (w : List U) (s : S) :
    0 ≤ genRunDist A clock t μ w s := by
  induction w generalizing t μ with
  | nil => exact hμ s
  | cons u us ih => exact ih (t + 1) (genAdvanceDist_nonneg A (clock t) u hμ)

theorem genRunDist_sum {C S R U Y : Type} [Fintype S] [Fintype R]
    (A : GenRandMachine C S R U Y) (clock : ℕ → C) (t : ℕ) {μ : S → ℝ}
    (hsum : ∑ s : S, μ s = 1) (w : List U) :
    ∑ s : S, genRunDist A clock t μ w s = 1 := by
  induction w generalizing t μ with
  | nil => exact hsum
  | cons u us ih => exact ih (t + 1) (genAdvanceDist_sum A (clock t) u hsum)

def genFailProb {C S R U Y : Type} [Fintype S] [Fintype R] (A : GenRandMachine C S R U Y)
    (clock : ℕ → C) (ok : List U → Y → Prop) (w : List U) : ℝ :=
  ∑ s : S, genRunDist A clock 0 A.init w s *
    ∑ r : R, if ok w (A.read (clock w.length) s r) then 0 else A.coin r

def GenRandSafe {C S R U Y : Type} [Fintype S] [Fintype R] (A : GenRandMachine C S R U Y)
    (clock : ℕ → C) (ok : List U → Y → Prop) (η : ℝ) : Prop :=
  ∀ w, genFailProb A clock ok w ≤ η

def ofRandMachine {C S U Y : Type} [Fintype S]
    (A : RandomizedCheckpoint.RandMachine C S U Y) : GenRandMachine C S Unit U Y where
  init := A.init
  init_nonneg := A.init_nonneg
  init_sum := A.init_sum
  step := A.step
  step_nonneg := A.step_nonneg
  step_sum := A.step_sum
  coin _ := 1
  coin_nonneg _ := zero_le_one
  coin_sum := by simp
  read c s _ := A.read c s

theorem genFailProb_ofRandMachine {C S U Y : Type} [Fintype S]
    (A : RandomizedCheckpoint.RandMachine C S U Y) (clock : ℕ → C)
    (ok : List U → Y → Prop) (w : List U) :
    genFailProb (ofRandMachine A) clock ok w = RandomizedCheckpoint.failProb A clock ok w := by
  have hrun (t : ℕ) (μ : S → ℝ) (v : List U) :
      genRunDist (ofRandMachine A) clock t μ v = RandomizedCheckpoint.runDist A clock t μ v := by
    induction v generalizing t μ with
    | nil => rfl
    | cons u us ih => exact ih (t + 1) _
  unfold genFailProb RandomizedCheckpoint.failProb
  rw [hrun]
  refine Finset.sum_congr rfl fun s _ => ?_
  by_cases h : ok w (A.read (clock w.length) s) <;> simp [ofRandMachine, h]

structure RandOffline (K : ℕ) (R U Y : Type) [Fintype R] where
  enc : List U → Fin K → ℝ
  enc_nonneg : ∀ w s, 0 ≤ enc w s
  enc_sum : ∀ w, ∑ s : Fin K, enc w s = 1
  coin : R → ℝ
  coin_nonneg : ∀ r, 0 ≤ coin r
  coin_sum : ∑ r : R, coin r = 1
  dec : Fin K → R → Y

def offlineFailProb {K : ℕ} {R U Y : Type} [Fintype R] (E : RandOffline K R U Y)
    (ok : List U → Y → Prop) (w : List U) : ℝ :=
  ∑ s : Fin K, E.enc w s * ∑ r : R, if ok w (E.dec s r) then 0 else E.coin r

def RandOfflineSafe {K : ℕ} {R U Y : Type} [Fintype R] (E : RandOffline K R U Y)
    (ok : List U → Y → Prop) (η : ℝ) : Prop :=
  ∀ w, offlineFailProb E ok w ≤ η

/-! ## Universal randomized disjoint-chain lower bounds -/

private theorem one_sub_fail_formula {S R Y : Type} [Fintype S] [Fintype R]
    (μ : S → ℝ) (hμ1 : ∑ s : S, μ s = 1)
    (coin : R → ℝ) (hcoin1 : ∑ r : R, coin r = 1)
    (pred : S → R → Y) (okW : Y → Prop) :
    1 - (∑ s : S, μ s * ∑ r : R, if okW (pred s r) then 0 else coin r) =
      ∑ s : S, μ s * ∑ r : R, if okW (pred s r) then coin r else 0 := by
  have hpart (s : S) :
      (∑ r : R, if okW (pred s r) then coin r else 0) +
      (∑ r : R, if okW (pred s r) then 0 else coin r) = 1 := by
    rw [← Finset.sum_add_distrib]
    have hpt : ∀ r : R,
        (if okW (pred s r) then coin r else 0) + (if okW (pred s r) then 0 else coin r) =
        coin r := fun r => by by_cases h : okW (pred s r) <;> simp [h]
    simp_rw [hpt]
    exact hcoin1
  have hsum :
      (∑ s : S, μ s * ∑ r : R, if okW (pred s r) then coin r else 0) +
      (∑ s : S, μ s * ∑ r : R, if okW (pred s r) then 0 else coin r) = 1 := by
    rw [← Finset.sum_add_distrib]
    calc
      ∑ s : S, (μ s * (∑ r : R, if okW (pred s r) then coin r else 0) +
          μ s * (∑ r : R, if okW (pred s r) then 0 else coin r))
          = ∑ s : S, μ s *
              ((∑ r : R, if okW (pred s r) then coin r else 0) +
               (∑ r : R, if okW (pred s r) then 0 else coin r)) := by
            refine Finset.sum_congr rfl fun s _ => ?_; ring
      _ = ∑ s : S, μ s * 1 := Finset.sum_congr rfl fun s _ => by rw [hpart s]
      _ = 1 := by simpa using hμ1
  linarith

private theorem weighted_disjoint_double_count {K m : ℕ} {R Y : Type} [Fintype R]
    (coin : R → ℝ) (hcoin0 : ∀ r, 0 ≤ coin r) (hcoin1 : ∑ r : R, coin r = 1)
    (μ : Fin m → Fin K → ℝ) (hμ0 : ∀ i s, 0 ≤ μ i s) (hμ1 : ∀ i, ∑ s : Fin K, μ i s = 1)
    (pred : Fin K → R → Y) (P : Fin m → Y → Prop)
    (hdisj : ∀ i j, i ≠ j → ∀ y, ¬ (P i y ∧ P j y)) :
    (∑ i : Fin m, ∑ s : Fin K, μ i s * ∑ r : R, if P i (pred s r) then coin r else 0) ≤
      (K : ℝ) := by
  have hle_one (i : Fin m) (s : Fin K) : μ i s ≤ 1 := by
    calc
      μ i s ≤ ∑ s' : Fin K, μ i s' :=
        Finset.single_le_sum (fun s' _ => hμ0 i s') (Finset.mem_univ s)
      _ = 1 := hμ1 i
  have hdrop :
      (∑ i : Fin m, ∑ s : Fin K, μ i s * (∑ r : R, if P i (pred s r) then coin r else 0)) ≤
      (∑ i : Fin m, ∑ s : Fin K, (∑ r : R, if P i (pred s r) then coin r else 0)) := by
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun s _ => ?_
    have hrnonneg : (0 : ℝ) ≤ (∑ r : R, if P i (pred s r) then coin r else 0) :=
      Finset.sum_nonneg fun r _ => by by_cases h : P i (pred s r) <;> simp [h, hcoin0 r]
    simpa [one_mul] using mul_le_mul_of_nonneg_right (hle_one i s) hrnonneg
  have hswap :
      (∑ i : Fin m, ∑ s : Fin K, ∑ r : R, if P i (pred s r) then coin r else 0) =
      ∑ s : Fin K, ∑ r : R, ∑ i : Fin m, if P i (pred s r) then coin r else 0 := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_comm
  have huniq (s : Fin K) (r : R) :
      (∑ i : Fin m, if P i (pred s r) then coin r else 0) ≤ coin r := by
    by_cases hex : ∃ i₀ : Fin m, P i₀ (pred s r)
    · obtain ⟨i₀, hi₀⟩ := hex
      have hsingle : (∑ i : Fin m, if P i (pred s r) then coin r else 0) = coin r := by
        calc
          ∑ i : Fin m, (if P i (pred s r) then coin r else 0)
              = (if P i₀ (pred s r) then coin r else 0) :=
                Finset.sum_eq_single i₀
                  (fun i _ hne => by
                    have hnot : ¬ P i (pred s r) := fun hi => hdisj i i₀ hne _ ⟨hi, hi₀⟩
                    simp [hnot])
                  (fun hnot => False.elim (hnot (Finset.mem_univ i₀)))
          _ = coin r := by simp [hi₀]
      exact hsingle.le
    · have hzero : (∑ i : Fin m, if P i (pred s r) then coin r else 0) = 0 :=
        Finset.sum_eq_zero fun i _ => by
          have hnot : ¬ P i (pred s r) := fun hi => hex ⟨i, hi⟩
          simp [hnot]
      rw [hzero]
      exact hcoin0 r
  calc
    (∑ i : Fin m, ∑ s : Fin K, μ i s * ∑ r : R, if P i (pred s r) then coin r else 0)
        ≤ ∑ s : Fin K, ∑ r : R, ∑ i : Fin m, if P i (pred s r) then coin r else 0 :=
          hdrop.trans_eq hswap
    _ ≤ ∑ s : Fin K, ∑ r : R, coin r :=
          Finset.sum_le_sum fun s _ => Finset.sum_le_sum fun r _ => huniq s r
    _ = ∑ _s : Fin K, (1 : ℝ) := Finset.sum_congr rfl fun _ _ => hcoin1
    _ = (K : ℝ) := by simp

private lemma weighted_chain_lower_of_fail {K m : ℕ} {R Y : Type} [Fintype R]
    (coin : R → ℝ) (hcoin0 : ∀ r, 0 ≤ coin r) (hcoin1 : ∑ r : R, coin r = 1)
    (μ : Fin m → Fin K → ℝ) (hμ0 : ∀ i s, 0 ≤ μ i s) (hμ1 : ∀ i, ∑ s : Fin K, μ i s = 1)
    (pred : Fin K → R → Y) (P : Fin m → Y → Prop) {η : ℝ}
    (hfail : ∀ i, ∑ s : Fin K, μ i s * (∑ r : R, if P i (pred s r) then 0 else coin r) ≤ η)
    (hdisj : ∀ i j, i ≠ j → ∀ y, ¬ (P i y ∧ P j y)) :
    (1 - η) * (m : ℝ) ≤ (K : ℝ) := by
  have hpass (i : Fin m) :
      1 - η ≤ ∑ s : Fin K, μ i s * ∑ r : R, if P i (pred s r) then coin r else 0 := by
    have hsub := sub_le_sub_left (hfail i) 1
    rwa [one_sub_fail_formula (μ i) (hμ1 i) coin hcoin1 pred (P i)] at hsub
  have hsum :
      (1 - η) * (m : ℝ) ≤
      ∑ i : Fin m, ∑ s : Fin K, μ i s * ∑ r : R, if P i (pred s r) then coin r else 0 := by
    calc
      (1 - η) * (m : ℝ) = ∑ _i : Fin m, (1 - η) := by
        rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul, mul_comm]
      _ ≤ _ := Finset.sum_le_sum fun i _ => hpass i
  exact hsum.trans (weighted_disjoint_double_count coin hcoin0 hcoin1 μ hμ0 hμ1 pred P hdisj)

/-- Universal disjoint-chain lower bound for generalized randomized checkpoint machines. -/
theorem randomized_chain_lower {C R U Y : Type} [Fintype R] {K m : ℕ}
    (A : GenRandMachine C (Fin K) R U Y) (clock : ℕ → C) (ok : List U → Y → Prop)
    {η : ℝ} (safe : GenRandSafe A clock ok η) (c₀ : C) (words : Fin m → List U)
    (hclk : ∀ i, clock (words i).length = c₀)
    (hdisj : ∀ i j, i ≠ j → ∀ y, ¬ (ok (words i) y ∧ ok (words j) y)) :
    (1 - η) * (m : ℝ) ≤ (K : ℝ) := by
  let μ : Fin m → Fin K → ℝ := fun i => genRunDist A clock 0 A.init (words i)
  exact weighted_chain_lower_of_fail A.coin A.coin_nonneg A.coin_sum μ
    (fun i s => genRunDist_nonneg A clock 0 A.init_nonneg (words i) s)
    (fun i => genRunDist_sum A clock 0 A.init_sum (words i))
    (A.read c₀) (fun i y => ok (words i) y)
    (fun i => by
      have hsafe := safe (words i)
      unfold genFailProb at hsafe
      rwa [hclk i] at hsafe)
    hdisj

/-- Disjoint-chain lower bound directly for `RandomizedCheckpoint.RandMachine`. -/
theorem randMachine_chain_lower {C U Y : Type} {K m : ℕ}
    (A : RandomizedCheckpoint.RandMachine C (Fin K) U Y) (clock : ℕ → C)
    (ok : List U → Y → Prop) {η : ℝ} (safe : RandomizedCheckpoint.RandSafe A clock ok η)
    (c₀ : C) (words : Fin m → List U) (hclk : ∀ i, clock (words i).length = c₀)
    (hdisj : ∀ i j, i ≠ j → ∀ y, ¬ (ok (words i) y ∧ ok (words j) y)) :
    (1 - η) * (m : ℝ) ≤ (K : ℝ) := by
  have hsafe : GenRandSafe (ofRandMachine A) clock ok η := fun w => by
    rw [genFailProb_ofRandMachine]; exact safe w
  exact randomized_chain_lower (ofRandMachine A) clock ok hsafe c₀ words hclk hdisj

/-- Disjoint-chain lower bound for randomized one-shot offline compressors. -/
theorem randomized_offline_chain_lower {K m : ℕ} {R U Y : Type} [Fintype R]
    (E : RandOffline K R U Y) (ok : List U → Y → Prop) {η : ℝ}
    (safe : RandOfflineSafe E ok η) (words : Fin m → List U)
    (hdisj : ∀ i j, i ≠ j → ∀ y, ¬ (ok (words i) y ∧ ok (words j) y)) :
    (1 - η) * (m : ℝ) ≤ (K : ℝ) := by
  exact weighted_chain_lower_of_fail E.coin E.coin_nonneg E.coin_sum
    (fun i => E.enc (words i)) (fun i => E.enc_nonneg (words i))
    (fun i => E.enc_sum (words i)) E.dec (fun i y => ok (words i) y)
    (fun i => safe (words i)) hdisj

/-! ## Tight randomized lower bounds for exponential RC and offline power-law -/

theorem rc_randomized_clocked_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ {η : ℝ}, η ≤ 1 →
      ∀ {R : Type} [Fintype R] {K : ℕ} (A : GenRandClocked (Fin K) R Bool ℝ),
        GenRandSafe A id (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) η →
          (1 - η) * (RCFull.L δ : ℝ) ≤ (c : ℝ) * (K : ℝ) := by
  obtain ⟨e, he, base⟩ := RCFull.dyadic_scale (hl.trans lh).le hh (show 0 < l / 4 by positivity)
  have hb : 2 ≤ 2 ^ e := Nat.le_pow he
  obtain ⟨G, ε, hε, hexp⟩ := RCFull.precision_scale (pow_pos hl (k + 1))
    (pow_lt_one₀ hl.le (lh.trans hh) (by omega : k + 1 ≠ 0)) (pow_pos hl k)
  refine ⟨G * e, ε, hε, ?_⟩
  intro δ hδ η hη R _ K A safe
  obtain ⟨T, hTp, _hM, hL, hcut⟩ := hexp δ hδ
  rw [← pow_mul, ← pow_add] at hcut
  let B := 2 ^ e
  let n := Nat.log B T + 1
  let r (i : ℕ) := (k + 1) * B ^ i
  let f (i : Fin n) : List Bool :=
    List.replicate (r n - r i.val) false ++ RCFull.probeWord (r i.val - k) k
  have hr_mono : Monotone r := fun _ _ hij =>
    Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) hij)
  have hr_start : k ≤ r 0 := by simp [r]
  have hr_k (i : ℕ) : r i - k + k = r i := Nat.sub_add_cancel (hr_start.trans (hr_mono (Nat.zero_le i)))
  have hlen (i : Fin n) : (f i).length = r n := by
    have ri : r i.val ≤ r n := hr_mono i.isLt.le
    have hk_ri := hr_k i.val
    change (List.replicate (r n - r i.val) false ++
      (List.replicate (r i.val - k) true ++ List.replicate k false)).length = r n
    simp only [List.length_append, List.length_replicate]
    omega
  have hval (a : ℝ) (i : Fin n) : RCFull.rcEval a (f i) = a ^ k - a ^ (r i.val) := by
    dsimp only [f]
    rw [RCFull.rcEval_append, RCFull.rcEval_replicate, RCFull.bit]
    simp only [Bool.false_eq_true, ite_false, zero_mul]
    rw [RCFull.probeWord, RCFull.rcEval_append, RCFull.rcEval_replicate, RCFull.rcEval_replicate]
    simp only [RCFull.bit, Bool.false_eq_true, ite_false, ite_true, zero_mul, one_mul,
      List.length_replicate, zero_add]
    have hpow : a ^ k * a ^ (r i.val - k) = a ^ r i.val := by
      rw [← pow_add, Nat.add_comm, hr_k i.val]
    linarith
  have early (i : Fin n) : 4 * δ ≤ l ^ (r i.val) := by
    have sc := (Nat.le_log_iff_pow_le (by omega : 1 < B) hTp.ne').mp (show i.val ≤ Nat.log B T by omega)
    exact hcut.trans (pow_le_pow_of_le_one hl.le (lh.trans hh).le
      (show (k + 1) * B ^ i.val ≤ k + (k + 1) * (2 * T) by nlinarith [Nat.mul_le_mul_left (k + 1) sc]))
  have hdisj : ∀ i j : Fin n, i ≠ j → ∀ y : ℝ,
      ¬ (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ) (f i) y ∧
         RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ) (f j) y) := by
    have half_case : ∀ i j : Fin n, i < j → ∀ y : ℝ,
        ¬ (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ) (f i) y ∧
           RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ) (f j) y) := by
      intro i j hij y ⟨hiOK, hjOK⟩
      have hiL := (abs_le.mp (hiOK l ⟨le_rfl, lh.le⟩)).1
      have hjH := (abs_le.mp (hjOK h ⟨lh.le, le_rfl⟩)).2
      rw [hval l i] at hiL
      rw [hval h j] at hjH
      have hpos_ri : 0 < r i.val := Nat.mul_pos (by omega) (Nat.pow_pos (by omega))
      have hstep_r : r (i.val + 1) = r i.val * B := by simp [r, pow_succ, Nat.mul_assoc]
      have hdrop := RCFull.scale_drop hl (hl.trans lh).le base hpos_ri
      rw [← hstep_r] at hdrop
      have hrj : h ^ r j.val ≤ h ^ r (i.val + 1) :=
        pow_le_pow_of_le_one (hl.trans lh).le hh.le (hr_mono hij)
      have hgap : l ^ r i.val - h ^ r j.val ≤ 2 * δ := by linarith
      have hlow : (3 / 4 : ℝ) * l ^ r i.val ≤ l ^ r i.val - h ^ r j.val := by linarith
      have hearly := early i
      linarith [hδ.1]
    intro i j hne y hboth
    rcases lt_trichotomy i j with hij | heq | hji
    · exact half_case i j hij y hboth
    · exact hne heq
    · exact half_case j i hji y ⟨hboth.2, hboth.1⟩
  have hchain := randomized_chain_lower A id (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ))
    safe (r n) f (fun i => by simp [hlen i]) hdisj
  have hL_le : RCFull.L δ ≤ G * e * n := by
    rw [Nat.mul_assoc]
    exact hL.trans (Nat.mul_le_mul_left G (RCFull.scale_count e T he))
  have hL_real : (RCFull.L δ : ℝ) ≤ ((G * e : ℕ) : ℝ) * (n : ℝ) := by exact_mod_cast hL_le
  have h1η : 0 ≤ 1 - η := sub_nonneg.mpr hη
  calc
    (1 - η) * (RCFull.L δ : ℝ) ≤ (1 - η) * (((G * e : ℕ) : ℝ) * (n : ℝ)) :=
      mul_le_mul_of_nonneg_left hL_real h1η
    _ = ((G * e : ℕ) : ℝ) * ((1 - η) * (n : ℝ)) := by ring
    _ ≤ ((G * e : ℕ) : ℝ) * (K : ℝ) :=
      mul_le_mul_of_nonneg_left hchain (Nat.cast_nonneg _)

/-- Specialized tight randomized RC lower bound for `RandomizedCheckpoint.RandClocked`. -/
theorem rc_randClocked_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ {η : ℝ}, η ≤ 1 →
      ∀ {K : ℕ} (A : RandomizedCheckpoint.RandClocked (Fin K) Bool ℝ),
        RandomizedCheckpoint.RandSafe A id (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) η →
          (1 - η) * (RCFull.L δ : ℝ) ≤ (c : ℝ) * (K : ℝ) := by
  obtain ⟨c, ε, hε, hmain⟩ := rc_randomized_clocked_lower hl lh hh k
  refine ⟨c, ε, hε, fun δ hδ η hη K A safe => hmain δ hδ hη (ofRandMachine A) (fun w => by
    rw [genFailProb_ofRandMachine]; exact safe w)⟩

/-- Tight randomized autonomous RC lower bound matching `rc_randomized_autonomous_upper` in `δ`. -/
theorem rc_randomized_autonomous_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ {η : ℝ}, η ≤ 1 →
      ∀ {K : ℕ} (A : RandomizedCheckpoint.RandAutonomous (Fin K) Bool ℝ),
        RandomizedCheckpoint.RandSafe A (fun _ => ()) (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) η →
          (1 - η) * (RCFull.L δ : ℝ) ≤ (c : ℝ) * (K : ℝ) := by
  obtain ⟨c, ε, hε, hmain⟩ := rc_randClocked_lower hl lh hh k
  refine ⟨c, ε, hε, fun δ hδ η hη K A safe => ?_⟩
  let B : RandomizedCheckpoint.RandClocked (Fin K) Bool ℝ :=
    { init := A.init, init_nonneg := A.init_nonneg, init_sum := A.init_sum,
      step := fun _ => A.step (), step_nonneg := fun _ => A.step_nonneg (),
      step_sum := fun _ => A.step_sum (), read := fun _ => A.read () }
  have hB : RandomizedCheckpoint.RandSafe B id (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) η := by
    intro w
    have hrun (t : ℕ) (μ : Fin K → ℝ) (v : List Bool) :
        RandomizedCheckpoint.runDist B id t μ v =
        RandomizedCheckpoint.runDist A (fun _ => ()) t μ v := by
      induction v generalizing t μ with
      | nil => rfl
      | cons u us ih => exact ih (t + 1) _
    have hfp : RandomizedCheckpoint.failProb B id (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) w =
        RandomizedCheckpoint.failProb A (fun _ => ())
          (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) w := by
      unfold RandomizedCheckpoint.failProb
      rw [hrun]
    rw [hfp]
    exact safe w
  exact hmain δ hδ hη B hB

private def plOnesProbe (n : ℕ) : List Bool := List.replicate n true ++ [false]

private theorem plPad_output (z : ℝ) (n : ℕ) (w : List Bool) :
    PowerLaw.output z (List.replicate n false ++ w) = PowerLaw.output z w := by
  simp only [PowerLaw.output, List.reverse_append, List.reverse_replicate, PowerLaw.mass_append]
  have hz : ∀ j, PowerLaw.mass z j (List.replicate n false) false = 0 := by
    induction n with
    | zero => intro j; simp [PowerLaw.mass]
    | succ n ih => intro j; simp [List.replicate_succ, PowerLaw.mass, ih]
  rw [hz (0 + w.reverse.length), add_zero]

private theorem plProbe_output (z : ℝ) (n : ℕ) :
    PowerLaw.output z (plOnesProbe n) = PowerLaw.tail z 1 - PowerLaw.tail z (n + 1) := by
  have ht : ∀ j, PowerLaw.mass z j (List.replicate n true) false =
      PowerLaw.tail z j - PowerLaw.tail z (j + n) := by
    induction n with
    | zero => intro j; simp [PowerLaw.mass]
    | succ n ih =>
      intro j
      rw [List.replicate_succ, PowerLaw.mass, ih (j + 1)]
      simp only [ite_true, PowerLaw.powerWeight]
      rw [show j + 1 + n = j + (n + 1) by omega]
      ring
  have hsplit : (plOnesProbe n).reverse = false :: List.replicate n true := by
    simp [plOnesProbe, List.reverse_append, List.reverse_replicate]
  simp only [PowerLaw.output, hsplit, PowerLaw.mass, Bool.false_eq_true, ite_false, zero_add]
  rw [ht 1]
  have h1n : 1 + n = n + 1 := by omega
  rw [h1n]

/-- Randomized one-shot offline power-law compression still requires `(1 - η) * Ω_{a,b}(log log (1/δ))` states. -/
theorem powerlaw_randomized_offline_lower {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ c > (0 : ℝ), ∃ δ₀ > (0 : ℝ),
      ∀ {δ η : ℝ}, δ ∈ Set.Ioo (0 : ℝ) δ₀ → η ≤ 1 →
        ∀ {K : ℕ} {R : Type} [Fintype R] (E : RandOffline K R Bool ℝ),
          RandOfflineSafe E (PowerLaw.Accurate a b δ) η →
            (1 - η) * (c * Real.log (-Real.log δ)) ≤ (K : ℝ) := by
  let B := ⌈(b + 1) / a⌉₊ + 2
  have B2 : 2 ≤ B := by dsimp [B]; omega
  have B1 : (1 : ℝ) < B := by exact_mod_cast (by omega : 1 < B)
  have hlogB : 0 < Real.log (B : ℝ) := Real.log_pos B1
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  have Ba : b + 1 ≤ (B : ℝ) * a := (div_le_iff₀ a0).mp
    ((Nat.le_ceil ((b + 1) / a)).trans (by dsimp [B]; push_cast; linarith))
  let X₀ : ℝ := max (Real.exp 1) (max (2 * Real.log 8) (4 * (b * Real.log 2) ^ 2))
  let δ₀ : ℝ := min ((2 : ℝ) ^ (-b) / 9) (Real.exp (-X₀))
  have hδ₀_pos : 0 < δ₀ := lt_min (by positivity) (Real.exp_pos _)
  refine ⟨1 / (2 * Real.log (B : ℝ)), by positivity, δ₀, hδ₀_pos, ?_⟩
  intro δ η hδ hη K R _ E safe
  have hδp : 0 < δ := hδ.1
  have h8small : 8 * δ < (2 : ℝ) ^ (-b) := by
    have h1 := hδ.2.trans_le (min_le_left ..)
    linarith
  have hXge : X₀ ≤ -Real.log δ := by
    have h2 : δ < Real.exp (-X₀) := hδ.2.trans_le (min_le_right ..)
    have hl := Real.log_lt_log hδp h2
    rw [Real.log_exp] at hl
    linarith
  have hlog_pos : 0 < -Real.log δ :=
    (lt_of_lt_of_le (Real.exp_pos 1) (le_max_left ..)).trans_le hXge
  have hsqrt : Real.sqrt (-Real.log δ) ≤ -Real.log (8 * δ) / (b * Real.log 2) := by
    let X := -Real.log δ
    have hX1 : 2 * Real.log 8 ≤ X := ((le_max_left ..).trans (le_max_right ..)).trans hXge
    have hX2 : 4 * (b * Real.log 2) ^ 2 ≤ X :=
      ((le_max_right ..).trans (le_max_right ..)).trans hXge
    have hhalf : X / 2 ≤ -Real.log (8 * δ) := by
      rw [Real.log_mul (by norm_num) hδp.ne']
      linarith
    have hsq : 2 * (b * Real.log 2) ≤ Real.sqrt X := by
      have hb2 : 0 ≤ 2 * (b * Real.log 2) := by positivity
      calc
        2 * (b * Real.log 2) = Real.sqrt ((2 * (b * Real.log 2)) ^ 2) :=
          (Real.sqrt_sq hb2).symm
        _ = Real.sqrt (4 * (b * Real.log 2) ^ 2) := by ring_nf
        _ ≤ Real.sqrt X := Real.sqrt_le_sqrt hX2
    have hmul : 2 * (b * Real.log 2) * Real.sqrt X ≤ X := by
      calc
        2 * (b * Real.log 2) * Real.sqrt X ≤ Real.sqrt X * Real.sqrt X :=
          mul_le_mul_of_nonneg_right hsq (Real.sqrt_nonneg _)
        _ = X := Real.mul_self_sqrt hlog_pos.le
    rw [le_div_iff₀ (mul_pos b0 hlog2)]
    linarith
  have h8δ : 0 < 8 * δ := by positivity
  have hratio_ge : 1 ≤ -Real.log (8 * δ) / (b * Real.log 2) := by
    have hexp1 : 1 ≤ -Real.log δ := by
      calc
        (1 : ℝ) ≤ Real.exp 1 := le_trans (by norm_num) (Real.add_one_le_exp 1)
        _ ≤ X₀ := le_max_left ..
        _ ≤ -Real.log δ := hXge
    have hs1 : 1 ≤ Real.sqrt (-Real.log δ) := by
      simpa using Real.sqrt_le_sqrt hexp1
    exact hs1.trans hsqrt
  have hlog_ratio_nonneg : 0 ≤ Real.log (-Real.log (8 * δ) / (b * Real.log 2)) / Real.log (B : ℝ) :=
    div_nonneg (Real.log_nonneg hratio_ge) hlogB.le
  let m := ⌊Real.log (-Real.log (8 * δ) / (b * Real.log 2)) / Real.log (B : ℝ)⌋₊
  let p (i : ℕ) := 2 ^ (B ^ i)
  have bp (i : ℕ) : 1 ≤ B ^ i := Nat.one_le_pow _ _ (by omega)
  have p2 (i : ℕ) : 2 ≤ p i := by simpa [p] using Nat.pow_le_pow_right (by decide : 0 < 2) (bp i)
  have pm : Monotone p := fun _ _ le =>
    Nat.pow_le_pow_right (by decide) (Nat.pow_le_pow_right (by omega) le)
  let w (i : Fin (m + 1)) :=
    List.replicate (p m - p i.val) false ++ plOnesProbe (p i.val - 2)
  have value (i : Fin (m + 1)) (z : ℝ) :
      PowerLaw.output z (w i) = PowerLaw.tail z 1 - (p i.val : ℝ) ^ (-z) := by
    dsimp only [w]
    rw [plPad_output, plProbe_output]
    unfold PowerLaw.tail
    congr 2
    exact_mod_cast (show p i.val - 2 + 1 + 1 = p i.val by have := p2 i.val; omega)
  have hlog_neg : 0 < -Real.log (8 * δ) := by
    have hlt1 : 8 * δ < 1 := by
      have hpow : (2 : ℝ) ^ (-b) ≤ 1 := by
        rw [← Real.rpow_zero (2 : ℝ)]
        exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (by linarith)
      linarith
    exact neg_pos.mpr (Real.log_neg h8δ hlt1)
  have hm_pow : (B : ℝ) ^ m ≤ -Real.log (8 * δ) / (b * Real.log 2) := by
    have hfl : (m : ℝ) ≤ Real.log (-Real.log (8 * δ) / (b * Real.log 2)) / Real.log (B : ℝ) :=
      Nat.floor_le hlog_ratio_nonneg
    have hmul : (m : ℝ) * Real.log (B : ℝ) ≤ Real.log (-Real.log (8 * δ) / (b * Real.log 2)) :=
      (le_div_iff₀ hlogB).mp hfl
    have hexp := Real.exp_le_exp.mpr hmul
    rw [Real.exp_log (div_pos hlog_neg (mul_pos b0 hlog2))] at hexp
    rwa [← Real.rpow_natCast, Real.rpow_def_of_pos (by linarith), mul_comm (Real.log (B : ℝ))]
  have h8δ_le : 8 * δ ≤ (2 : ℝ) ^ (-b * (B : ℝ) ^ m) := by
    have hle : b * Real.log 2 * (B : ℝ) ^ m ≤ -Real.log (8 * δ) := by
      have := (le_div_iff₀ (mul_pos b0 hlog2)).mp hm_pow
      linarith
    have hexp := Real.exp_le_exp.mpr (show Real.log (8 * δ) ≤ (-b * (B : ℝ) ^ m) * Real.log 2 by linarith)
    rw [Real.exp_log h8δ] at hexp
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2)]
    simpa [mul_comm] using hexp
  have hdisj : ∀ i j : Fin (m + 1), i ≠ j → ∀ y : ℝ,
      ¬ (PowerLaw.Accurate a b δ (w i) y ∧ PowerLaw.Accurate a b δ (w j) y) := by
    have half_case : ∀ i j : Fin (m + 1), i < j → ∀ y : ℝ,
        ¬ (PowerLaw.Accurate a b δ (w i) y ∧ PowerLaw.Accurate a b δ (w j) y) := by
      intro i j hij y ⟨hiOK, hjOK⟩
      have hiL := (abs_le.mp (hiOK b ⟨hab.le, le_rfl⟩)).1
      have hjH := (abs_le.mp (hjOK a ⟨le_rfl, hab.le⟩)).2
      rw [value i b] at hiL
      rw [value j a] at hjH
      have ppos : 0 < (p i.val : ℝ) := by exact_mod_cast (by have := p2 i.val; omega : 0 < p i.val)
      have p1 : 1 ≤ (p i.val : ℝ) := by exact_mod_cast (by have := p2 i.val; omega : 1 ≤ p i.val)
      have hnxt : (p (i.val + 1) : ℝ) ^ (-a) ≤ (p i.val : ℝ) ^ (-b) / 2 := by
        have eq : p (i.val + 1) = (p i.val) ^ B := by dsimp [p]; rw [pow_succ B, pow_mul]
        rw [eq, Nat.cast_pow, ← Real.rpow_natCast_mul ppos.le]
        have h := Real.rpow_le_rpow_of_exponent_le p1 (show (B : ℝ) * (-a) ≤ -b + (-1) by linarith)
        rw [Real.rpow_add ppos, Real.rpow_neg_one, ← div_eq_mul_inv] at h
        exact h.trans (div_le_div_of_nonneg_left (by positivity) (by norm_num) (by exact_mod_cast p2 i.val))
      have pj_le : (p j.val : ℝ) ^ (-a) ≤ (p (i.val + 1) : ℝ) ^ (-a) :=
        Real.rpow_le_rpow_of_nonpos (by exact_mod_cast (by have := p2 (i.val + 1); omega : 0 < p (i.val + 1)))
          (by exact_mod_cast pm hij) (by linarith)
      have hm_nat : i.val ≤ m := Nat.lt_succ_iff.mp i.isLt
      have hpm_le : (p i.val : ℝ) ≤ (p m : ℝ) := Nat.cast_le.mpr (pm hm_nat)
      have hcost : (2 : ℝ) ^ (-b * (B : ℝ) ^ m) ≤ (p i.val : ℝ) ^ (-b) := by
        have hm' := Real.rpow_le_rpow_of_nonpos ppos hpm_le (by linarith : -b ≤ 0)
        simpa [p, ← Real.rpow_natCast_mul (by norm_num : (0 : ℝ) ≤ 2), mul_comm] using hm'
      unfold PowerLaw.diameter at hiL hjH
      linarith
    intro i j hne y hboth
    rcases lt_trichotomy i j with hij | heq | hji
    · exact half_case i j hij y hboth
    · exact hne heq
    · exact half_case j i hji y ⟨hboth.2, hboth.1⟩
  have hchain := randomized_offline_chain_lower E (PowerLaw.Accurate a b δ) safe w hdisj
  have hm_lt : Real.log (-Real.log (8 * δ) / (b * Real.log 2)) / Real.log (B : ℝ) < (m : ℝ) + 1 :=
    Nat.lt_floor_add_one _
  have hsqrt_pos : 0 < Real.sqrt (-Real.log δ) := Real.sqrt_pos.mpr hlog_pos
  have hl1 : Real.log (Real.sqrt (-Real.log δ)) ≤ Real.log (-Real.log (8 * δ) / (b * Real.log 2)) :=
    Real.log_le_log hsqrt_pos hsqrt
  rw [Real.sqrt_eq_rpow, Real.log_rpow hlog_pos] at hl1
  have hm_step :
      (1 / (2 * Real.log (B : ℝ))) * Real.log (-Real.log δ) ≤ ((m + 1 : ℕ) : ℝ) := by
    have hl2 : (1 / (2 * Real.log (B : ℝ))) * Real.log (-Real.log δ) ≤
        Real.log (-Real.log (8 * δ) / (b * Real.log 2)) / Real.log (B : ℝ) := by
      calc
        (1 / (2 * Real.log (B : ℝ))) * Real.log (-Real.log δ)
            = ((1 / 2 : ℝ) * Real.log (-Real.log δ)) / Real.log (B : ℝ) := by ring
        _ ≤ Real.log (-Real.log (8 * δ) / (b * Real.log 2)) / Real.log (B : ℝ) :=
          div_le_div_of_nonneg_right hl1 hlogB.le
    exact hl2.trans (by push_cast; linarith [hm_lt])
  have h1η : 0 ≤ 1 - η := sub_nonneg.mpr hη
  calc
    (1 - η) * ((1 / (2 * Real.log (B : ℝ))) * Real.log (-Real.log δ))
        ≤ (1 - η) * ((m + 1 : ℕ) : ℝ) := mul_le_mul_of_nonneg_left hm_step h1η
    _ ≤ (K : ℝ) := hchain

/-! ## Zero-error Las Vegas collapse to deterministic machines -/

/-- Any zero-error (`η = 0`) discrete randomized machine determinizes onto the exact same
`Fin K` state space, inheriting all deterministic lower bounds. -/
theorem las_vegas_determinize {C U Y : Type} {K : ℕ}
    (A : RandomizedCheckpoint.RandMachine C (Fin K) U Y) (clock : ℕ → C)
    (ok : List U → Y → Prop) (h0 : RandomizedCheckpoint.RandSafe A clock ok 0) :
    ∃ B : Checkpoint.Machine C (Fin K) U Y, ∀ w, ok w (Checkpoint.output B clock w) := by
  have hex0 : ∃ s₀ : Fin K, 0 < A.init s₀ := by
    by_contra! hall
    have hsum : ∑ s : Fin K, A.init s ≤ 0 := Finset.sum_nonpos fun s _ => hall s
    linarith [A.init_sum]
  have hexStep (c : C) (s : Fin K) (u : U) : ∃ s' : Fin K, 0 < A.step c s u s' := by
    by_contra! hall
    have hsum : ∑ s' : Fin K, A.step c s u s' ≤ 0 := Finset.sum_nonpos fun s' _ => hall s'
    linarith [A.step_sum c s u]
  choose s₀ hs₀ using hex0
  choose stepDet hstepDet using hexStep
  let B : Checkpoint.Machine C (Fin K) U Y :=
    { start := s₀, step := stepDet, read := A.read }
  refine ⟨B, fun w => ?_⟩
  have hpos : 0 < RandomizedCheckpoint.runDist A clock 0 A.init w (Checkpoint.run B clock 0 B.start w) := by
    suffices gen : ∀ (t : ℕ) (μ : Fin K → ℝ) (q : Fin K) (v : List U),
        0 < μ q → (∀ s, 0 ≤ μ s) →
        0 < RandomizedCheckpoint.runDist A clock t μ v (Checkpoint.run B clock t q v) by
      exact gen 0 A.init B.start w hs₀ A.init_nonneg
    intro t μ q v hq hμ0
    induction v generalizing t μ q with
    | nil => exact hq
    | cons u us ih =>
      refine ih (t + 1) (RandomizedCheckpoint.advanceDist A (clock t) u μ)
        (B.step (clock t) q u) ?_ (RandomizedCheckpoint.advanceDist_nonneg A (clock t) u hμ0)
      unfold RandomizedCheckpoint.advanceDist
      have hsingle : μ q * A.step (clock t) q u (B.step (clock t) q u) ≤
          ∑ s : Fin K, μ s * A.step (clock t) s u (B.step (clock t) q u) :=
        Finset.single_le_sum (fun s _ => mul_nonneg (hμ0 s) (A.step_nonneg (clock t) s u _))
          (Finset.mem_univ q)
      have hterm : 0 < μ q * A.step (clock t) q u (B.step (clock t) q u) :=
        mul_pos hq (hstepDet (clock t) q u)
      exact hterm.trans_le hsingle
  by_contra hnot
  let sEnd := Checkpoint.run B clock 0 B.start w
  have hfp := h0 w
  have hterm : RandomizedCheckpoint.runDist A clock 0 A.init w sEnd ≤
      RandomizedCheckpoint.failProb A clock ok w := by
    unfold RandomizedCheckpoint.failProb
    have hle := Finset.single_le_sum (f := fun s : Fin K =>
        if ok w (A.read (clock w.length) s) then 0
        else RandomizedCheckpoint.runDist A clock 0 A.init w s)
      (fun s _ => by
        split <;> [exact le_rfl; exact RandomizedCheckpoint.runDist_nonneg A clock 0 A.init_nonneg w s])
      (Finset.mem_univ sEnd)
    have hiff : (if ok w (A.read (clock w.length) sEnd) then (0 : ℝ)
        else RandomizedCheckpoint.runDist A clock 0 A.init w sEnd) =
        RandomizedCheckpoint.runDist A clock 0 A.init w sEnd := ite_eq_right hnot
    exact hiff ▸ hle
  linarith

theorem las_vegas_rc_autonomous_lower {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1) (k : ℕ) :
    ∃ (c : ℕ) (ε : ℝ), 0 < ε ∧ ∀ δ ∈ Set.Ioc 0 ε, ∀ {K : ℕ}
      (A : RandomizedCheckpoint.RandAutonomous (Fin K) Bool ℝ),
        RandomizedCheckpoint.RandSafe A (fun _ => ()) (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) 0 →
          RCFull.M δ ≤ c * K := by
  obtain ⟨c, ε, hε, hlow⟩ := RCFull.scalar_lower_rate hl lh hh k
  refine ⟨c, ε, hε, fun δ hδ K A safe => ?_⟩
  obtain ⟨B, hB⟩ := las_vegas_determinize A (fun _ => ())
    (RCFull.Valid l h ((h ^ k - l ^ k) / 2 + δ)) safe
  simpa using (hlow δ hδ).1 (Fin K) B hB

theorem las_vegas_powerlaw_narrow_lower {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) (hsub : b < a + 1) :
    ∃ c > (0 : ℝ), ∃ δ₀ > (0 : ℝ), ∀ δ ∈ Set.Ioo (0 : ℝ) δ₀,
      ∀ {K : ℕ} (A : RandomizedCheckpoint.RandClocked (Fin K) Bool ℝ),
        RandomizedCheckpoint.RandSafe A id (PowerLaw.Accurate a b δ) 0 →
          c * δ ^ (-(1 - (b - a)) / b) ≤ (K : ℝ) := by
  obtain ⟨c, hc, δ₀, hδ₀, hlow⟩ := PowerLaw.narrow_spread_lower ha hab hsub
  refine ⟨c, hc, δ₀, hδ₀, fun δ hδ K A safe => ?_⟩
  obtain ⟨B, hB⟩ := las_vegas_determinize A id (PowerLaw.Accurate a b δ) safe
  exact hlow δ hδ B hB

/-! ## Adaptive stopping breaks oblivious Morris approximate counting -/

def morrisStepDist (α : ℝ) (μ : ℕ → ℝ) (k : ℕ) : ℝ :=
  (if k = 0 then 0 else μ (k - 1) * RandomizedCheckpoint.pUp α (k - 1)) +
    μ k * (1 - RandomizedCheckpoint.pUp α k)

def morrisSurvive (α ε : ℝ) : ℕ → ℕ → ℝ
  | 0, k => if k = 0 then 1 else 0
  | t + 1, k =>
      if |RandomizedCheckpoint.morrisVal α k - ((t + 1 : ℕ) : ℝ)| ≤ ε * ((t + 1 : ℕ) : ℝ)
      then morrisStepDist α (morrisSurvive α ε t) k
      else 0

def surviveProb (α ε : ℝ) (t : ℕ) : ℝ :=
  ∑ k ∈ Finset.range (t + 1), morrisSurvive α ε t k

private lemma pUp_mem_Icc {α : ℝ} (hα : 0 < α) (j : ℕ) :
    RandomizedCheckpoint.pUp α j ∈ Set.Icc (0 : ℝ) 1 := by
  unfold RandomizedCheckpoint.pUp
  rw [zpow_neg, zpow_natCast]
  exact ⟨by positivity, inv_le_one_of_one_le₀ (one_le_pow₀ (by linarith))⟩

private theorem morrisStepDist_nonneg {α : ℝ} (hα : 0 < α) {μ : ℕ → ℝ}
    (hμ : ∀ k, 0 ≤ μ k) (k : ℕ) : 0 ≤ morrisStepDist α μ k := by
  have hp (j : ℕ) := pUp_mem_Icc hα j
  unfold morrisStepDist
  have h1 : 0 ≤ if k = 0 then (0 : ℝ) else μ (k - 1) * RandomizedCheckpoint.pUp α (k - 1) := by
    split <;> [exact le_rfl; exact mul_nonneg (hμ (k - 1)) (hp (k - 1)).1]
  exact add_nonneg h1 (mul_nonneg (hμ k) (sub_nonneg.mpr (hp k).2))

private theorem morrisSurvive_nonneg {α : ℝ} (hα : 0 < α) (ε : ℝ) :
    ∀ t k, 0 ≤ morrisSurvive α ε t k
  | 0, k => by by_cases hk : k = 0 <;> simp [morrisSurvive, hk]
  | t + 1, k => by
    unfold morrisSurvive
    split
    · exact morrisStepDist_nonneg hα (morrisSurvive_nonneg hα ε t) k
    · exact le_rfl

private theorem morrisSurvive_support {α ε : ℝ} :
    ∀ t k, t < k → morrisSurvive α ε t k = 0
  | 0, k, hk => by simp [morrisSurvive, show k ≠ 0 by omega]
  | t + 1, k, hk => by
    unfold morrisSurvive
    split
    · unfold morrisStepDist
      have h1 : morrisSurvive α ε t (k - 1) = 0 := morrisSurvive_support t (k - 1) (by omega)
      have h2 : morrisSurvive α ε t k = 0 := morrisSurvive_support t k (by omega)
      simp [show k ≠ 0 by omega, h1, h2]
    · rfl

private theorem morrisStepDist_mono {α : ℝ} (hα : 0 < α) {μ ν : ℕ → ℝ}
    (hle : ∀ k, μ k ≤ ν k) (k : ℕ) :
    morrisStepDist α μ k ≤ morrisStepDist α ν k := by
  have hp (j : ℕ) := pUp_mem_Icc hα j
  unfold morrisStepDist
  refine add_le_add ?_ (mul_le_mul_of_nonneg_right (hle k) (sub_nonneg.mpr (hp k).2))
  split
  · exact le_rfl
  · exact mul_le_mul_of_nonneg_right (hle (k - 1)) (hp (k - 1)).1
private theorem morrisStepDist_sum {α : ℝ} (μ : ℕ → ℝ) (M : ℕ) (hsupp : ∀ k, M < k → μ k = 0) :
    ∑ k ∈ Finset.range (M + 2), morrisStepDist α μ k = ∑ k ∈ Finset.range (M + 1), μ k := by
  unfold morrisStepDist
  rw [Finset.sum_add_distrib, Finset.sum_range_succ' _ (M + 1)]
  have hzero0 : (if (0 : ℕ) = 0 then (0 : ℝ) else μ (0 - 1) * RandomizedCheckpoint.pUp α (0 - 1)) = 0 := by
    simp
  rw [hzero0, add_zero]
  have hshift :
      ∑ k ∈ Finset.range (M + 1),
        (if k + 1 = 0 then (0 : ℝ) else μ (k + 1 - 1) * RandomizedCheckpoint.pUp α (k + 1 - 1)) =
      ∑ k ∈ Finset.range (M + 1), μ k * RandomizedCheckpoint.pUp α k := by
    refine Finset.sum_congr rfl fun k _ => by simp
  have htail :
      ∑ k ∈ Finset.range (M + 2), μ k * (1 - RandomizedCheckpoint.pUp α k) =
      ∑ k ∈ Finset.range (M + 1), μ k * (1 - RandomizedCheckpoint.pUp α k) := by
    rw [Finset.sum_range_succ, hsupp (M + 1) (by omega), zero_mul, add_zero]
  rw [hshift, htail, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => by ring

private theorem morrisStepDist_iter_support {α : ℝ} (μ : ℕ → ℝ) (T : ℕ)
    (hsupp : ∀ k, T < k → μ k = 0) :
    ∀ s k, T + s < k → (morrisStepDist α)^[s] μ k = 0
  | 0, k, hk => hsupp k (by omega)
  | s + 1, k, hk => by
    rw [congrFun (Function.iterate_succ_apply' (morrisStepDist α) s μ) k]
    have ih1 := morrisStepDist_iter_support (α := α) μ T hsupp s (k - 1) (by omega)
    have ih2 := morrisStepDist_iter_support (α := α) μ T hsupp s k (by omega)
    rw [morrisStepDist, ih1, ih2]
    simp [show k ≠ 0 by omega]

private theorem morrisStepDist_iter_sum {α : ℝ} (μ : ℕ → ℝ) (T : ℕ)
    (hsupp : ∀ k, T < k → μ k = 0) :
    ∀ s, ∑ k ∈ Finset.range (T + s + 1), (morrisStepDist α)^[s] μ k =
      ∑ k ∈ Finset.range (T + 1), μ k
  | 0 => by simp
  | s + 1 => by
    rw [Function.iterate_succ_apply', show T + (s + 1) + 1 = (T + s) + 2 by omega]
    rw [morrisStepDist_sum _ (T + s) (morrisStepDist_iter_support μ T hsupp s)]
    exact morrisStepDist_iter_sum μ T hsupp s

private theorem morrisSurvive_le_iter {α ε : ℝ} (hα : 0 < α) (T : ℕ) :
    ∀ s k, morrisSurvive α ε (T + s) k ≤ (morrisStepDist α)^[s] (morrisSurvive α ε T) k
  | 0, k => le_rfl
  | s + 1, k => by
    rw [show T + (s + 1) = (T + s) + 1 by omega, Function.iterate_succ_apply']
    have ih : ∀ j, morrisSurvive α ε (T + s) j ≤
        (morrisStepDist α)^[s] (morrisSurvive α ε T) j := morrisSurvive_le_iter hα T s
    have hstep := morrisStepDist_mono hα ih k
    have hnonneg : 0 ≤ morrisStepDist α ((morrisStepDist α)^[s] (morrisSurvive α ε T)) k :=
      morrisStepDist_nonneg hα (fun j => (morrisSurvive_nonneg hα ε (T + s) j).trans (ih j)) k
    unfold morrisSurvive
    split
    · exact hstep
    · exact hnonneg

private theorem stay_put_lower {α : ℝ} (hα : 0 < α) (μ : ℕ → ℝ) (hμ0 : ∀ k, 0 ≤ μ k) :
    ∀ s k, μ k * (1 - RandomizedCheckpoint.pUp α k) ^ s ≤ (morrisStepDist α)^[s] μ k
  | 0, k => by simp
  | s + 1, k => by
    rw [Function.iterate_succ_apply', pow_succ, ← mul_assoc]
    have hnu0 : ∀ j, 0 ≤ (morrisStepDist α)^[s] μ j := by
      clear k
      induction s with
      | zero => exact hμ0
      | succ s' ih =>
        intro j
        rw [Function.iterate_succ_apply']
        exact morrisStepDist_nonneg hα ih j
    have hp (j : ℕ) := pUp_mem_Icc hα j
    have hfirst : 0 ≤ if k = 0 then (0 : ℝ) else
        ((morrisStepDist α)^[s] μ) (k - 1) * RandomizedCheckpoint.pUp α (k - 1) := by
      split <;> [exact le_rfl; exact mul_nonneg (hnu0 (k - 1)) (hp (k - 1)).1]
    have ih := stay_put_lower hα μ hμ0 s k
    have hstep : (morrisStepDist α)^[s + 1] μ k = morrisStepDist α ((morrisStepDist α)^[s] μ) k :=
      congrFun (Function.iterate_succ_apply' (morrisStepDist α) s μ) k
    have h2 : μ k * (1 - RandomizedCheckpoint.pUp α k) ^ s * (1 - RandomizedCheckpoint.pUp α k) ≤
        ((morrisStepDist α)^[s] μ k) * (1 - RandomizedCheckpoint.pUp α k) :=
      mul_le_mul_of_nonneg_right ih (sub_nonneg.mpr (hp k).2)
    have h3 : ((morrisStepDist α)^[s] μ k) * (1 - RandomizedCheckpoint.pUp α k) ≤
        morrisStepDist α ((morrisStepDist α)^[s] μ) k := by
      rw [morrisStepDist]
      exact le_add_of_nonneg_left hfirst
    exact h2.trans (hstep.symm ▸ h3)

private theorem exp_neg_two_mul_le_one_sub {x : ℝ} (hx0 : 0 ≤ x) (hx : x ≤ 1 / 2) :
    Real.exp (-2 * x) ≤ 1 - x := by
  have hexp : 1 + 2 * x ≤ Real.exp (2 * x) := by
    simpa [add_comm] using Real.add_one_le_exp (2 * x)
  have hprod : 1 ≤ (1 - x) * (1 + 2 * x) := by
    nlinarith [mul_nonneg hx0 (show 0 ≤ 1 - 2 * x by linarith)]
  have hdiv : 1 / (1 + 2 * x) ≤ 1 - x := (div_le_iff₀ (by linarith)).mpr hprod
  have hinv : Real.exp (-2 * x) ≤ 1 / (1 + 2 * x) := by
    rw [show (-2 * x) = -(2 * x) by ring, Real.exp_neg, one_div]
    exact inv_anti₀ (by linarith) hexp
  exact hinv.trans hdiv

private theorem pUp_eq_inv {α : ℝ} (hα : 0 < α) (k : ℕ) :
    RandomizedCheckpoint.pUp α k = 1 / (1 + α * RandomizedCheckpoint.morrisVal α k) := by
  unfold RandomizedCheckpoint.pUp RandomizedCheckpoint.morrisVal
  rw [zpow_neg, zpow_natCast, one_div]
  congr 1
  field_simp [hα.ne']
  ring

private theorem morris_epoch_contraction {α ε : ℝ} (hα0 : 0 < α) (_hα1 : α ≤ 1 / 2)
    (hε0 : 0 < ε) (hε1 : ε < 1) {T : ℕ}
    (hT1 : Nat.ceil (2 / ε) + 1 ≤ T)
    (hT2 : Nat.ceil (2 / (α * (1 - ε))) + 1 ≤ T) :
    let L := Nat.ceil (2 * ε / (1 - ε) * (T : ℝ)) + 1
    let c := Real.exp (-2 * (3 * ε / (α * (1 - ε) ^ 2)))
    surviveProb α ε (T + L) ≤ (1 - c) * surviveProb α ε T := by
  intro L c
  have h1ε : 0 < 1 - ε := sub_pos.mpr hε1
  have h1ε1 : 1 - ε ≤ 1 := by linarith
  have hT_pos : 0 < T := by omega
  have hTR : (0 : ℝ) < T := by exact_mod_cast hT_pos
  have hT_eps : 2 / ε ≤ (T : ℝ) :=
    (Nat.le_ceil _).trans (by exact_mod_cast (show Nat.ceil (2 / ε) ≤ T by omega))
  have h2_le_epsT : 2 ≤ ε * (T : ℝ) := by
    have h := (div_le_iff₀ hε0).mp hT_eps
    linarith
  have hT_alpha : 2 / (α * (1 - ε)) ≤ (T : ℝ) :=
    (Nat.le_ceil _).trans (by exact_mod_cast (show Nat.ceil (2 / (α * (1 - ε))) ≤ T by omega))
  have h2_le_den : 2 ≤ α * (1 - ε) * (T : ℝ) := by
    have h := (div_le_iff₀ (mul_pos hα0 h1ε)).mp hT_alpha
    linarith
  have hL_lt : (L : ℝ) ≤ 2 * ε / (1 - ε) * (T : ℝ) + 2 := by
    dsimp only [L]
    push_cast
    linarith [Nat.ceil_lt_add_one (show 0 ≤ 2 * ε / (1 - ε) * (T : ℝ) by positivity)]
  have hL_bound : (L : ℝ) ≤ 3 * ε / (1 - ε) * (T : ℝ) := by
    have h2_le_step : (2 : ℝ) ≤ ε / (1 - ε) * (T : ℝ) := by
      calc
        (2 : ℝ) ≤ ε * (T : ℝ) := h2_le_epsT
        _ ≤ ε * (T : ℝ) / (1 - ε) := le_div_self (by positivity) h1ε h1ε1
        _ = ε / (1 - ε) * (T : ℝ) := by ring
    have h3eq : 2 * ε / (1 - ε) * (T : ℝ) + ε / (1 - ε) * (T : ℝ) = 3 * ε / (1 - ε) * (T : ℝ) := by
      ring
    linarith
  have hL_gt : 2 * ε / (1 - ε) * (T : ℝ) < (L : ℝ) := by
    dsimp only [L]
    push_cast
    linarith [Nat.le_ceil (2 * ε / (1 - ε) * (T : ℝ))]
  have hepoch_sep : (1 + ε) * (T : ℝ) < (1 - ε) * ((T + L : ℕ) : ℝ) := by
    have hmul : 2 * ε * (T : ℝ) < (1 - ε) * (L : ℝ) := by
      have h := mul_lt_mul_of_pos_left hL_gt h1ε
      have heq : (1 - ε) * (2 * ε / (1 - ε) * (T : ℝ)) = 2 * ε * (T : ℝ) := by
        field_simp [h1ε.ne']
      linarith
    push_cast
    linarith
  let t0 := T - 1
  have ht0 : T = t0 + 1 := by omega
  have ht0R : ((t0 + 1 : ℕ) : ℝ) = (T : ℝ) := by exact_mod_cast ht0.symm
  have hstay_c (k : ℕ) (hk : 0 < morrisSurvive α ε T k) :
      c ≤ (1 - RandomizedCheckpoint.pUp α k) ^ L := by
    have hgood : |RandomizedCheckpoint.morrisVal α k - (T : ℝ)| ≤ ε * (T : ℝ) := by
      by_contra hbad
      have hbad0 : ¬ |RandomizedCheckpoint.morrisVal α k - ((t0 + 1 : ℕ) : ℝ)| ≤ ε * ((t0 + 1 : ℕ) : ℝ) := by
        simpa [ht0R] using hbad
      have hzero : morrisSurvive α ε T k = 0 := by
        rw [ht0]
        unfold morrisSurvive
        exact ite_eq_right hbad0
      linarith
    have hlo : (1 - ε) * (T : ℝ) ≤ RandomizedCheckpoint.morrisVal α k := by
      linarith [(abs_le.mp hgood).1]
    have hp_le : RandomizedCheckpoint.pUp α k ≤ 1 / (α * (1 - ε) * (T : ℝ)) := by
      have hm0 : 0 ≤ RandomizedCheckpoint.morrisVal α k := by
        unfold RandomizedCheckpoint.morrisVal
        exact div_nonneg (sub_nonneg.mpr (one_le_pow₀ (by linarith))) hα0.le
      have hprod0 : 0 ≤ α * RandomizedCheckpoint.morrisVal α k := mul_nonneg hα0.le hm0
      rw [pUp_eq_inv hα0 k, one_div_le_one_div (by linarith) (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left hlo hα0.le]
    have hp_half : RandomizedCheckpoint.pUp α k ≤ 1 / 2 :=
      hp_le.trans ((div_le_iff₀ (mul_pos (mul_pos hα0 h1ε) hTR)).mpr (by linarith))
    have hp0 : 0 ≤ RandomizedCheckpoint.pUp α k := by
      unfold RandomizedCheckpoint.pUp
      positivity
    have hpL_le : RandomizedCheckpoint.pUp α k * (L : ℝ) ≤ 3 * ε / (α * (1 - ε) ^ 2) := by
      calc
        RandomizedCheckpoint.pUp α k * (L : ℝ)
            ≤ (1 / (α * (1 - ε) * (T : ℝ))) * (3 * ε / (1 - ε) * (T : ℝ)) :=
              mul_le_mul hp_le hL_bound (Nat.cast_nonneg _) (by positivity)
        _ = 3 * ε / (α * (1 - ε) ^ 2) := by field_simp [hα0.ne', h1ε.ne', hTR.ne']
    have hexp_base := exp_neg_two_mul_le_one_sub hp0 hp_half
    calc
      c = Real.exp (-2 * (3 * ε / (α * (1 - ε) ^ 2))) := rfl
      _ ≤ Real.exp (-(2 * RandomizedCheckpoint.pUp α k) * (L : ℝ)) := by
            apply Real.exp_le_exp.mpr
            nlinarith
      _ = (Real.exp (-2 * RandomizedCheckpoint.pUp α k)) ^ L := by
            rw [← Real.exp_natCast_mul]
            ring_nf
      _ ≤ (1 - RandomizedCheckpoint.pUp α k) ^ L :=
            pow_le_pow_left₀ (Real.exp_pos _).le hexp_base L
  let νL := (morrisStepDist α)^[L] (morrisSurvive α ε T)
  have hpoint (k : ℕ) :
      morrisSurvive α ε (T + L) k ≤ νL k - c * morrisSurvive α ε T k := by
    have hμ0 (j : ℕ) := morrisSurvive_nonneg hα0 ε T j
    have hstay := stay_put_lower hα0 (morrisSurvive α ε T) hμ0 L k
    have hc_prod : c * morrisSurvive α ε T k ≤ morrisSurvive α ε T k * (1 - RandomizedCheckpoint.pUp α k) ^ L := by
      rcases eq_or_lt_of_le (hμ0 k) with hzero | hpos
      · simp [← hzero]
      · simpa [mul_comm] using mul_le_mul_of_nonneg_right (hstay_c k hpos) hpos.le
    by_cases hgood_end : |RandomizedCheckpoint.morrisVal α k - ((T + L : ℕ) : ℝ)| ≤ ε * ((T + L : ℕ) : ℝ)
    · have hdead_T : morrisSurvive α ε T k = 0 := by
        have hlo_end : (1 - ε) * ((T + L : ℕ) : ℝ) ≤ RandomizedCheckpoint.morrisVal α k := by
          linarith [(abs_le.mp hgood_end).1]
        have hbad_T : ¬ |RandomizedCheckpoint.morrisVal α k - ((t0 + 1 : ℕ) : ℝ)| ≤ ε * ((t0 + 1 : ℕ) : ℝ) := by
          intro hle
          rw [ht0R] at hle
          have hhi_T : RandomizedCheckpoint.morrisVal α k ≤ (1 + ε) * (T : ℝ) := by
            linarith [(abs_le.mp hle).2]
          linarith
        rw [ht0]
        unfold morrisSurvive
        exact ite_eq_right hbad_T
      rw [hdead_T, mul_zero, sub_zero]
      exact morrisSurvive_le_iter hα0 T L k
    · have hdead_end : morrisSurvive α ε (T + L) k = 0 := by
        have hposTL : ∃ m : ℕ, T + L = m + 1 := ⟨T + L - 1, by omega⟩
        obtain ⟨m, hm⟩ := hposTL
        have hmR : ((m + 1 : ℕ) : ℝ) = ((T + L : ℕ) : ℝ) := by exact_mod_cast hm.symm
        have hbad_end : ¬ |RandomizedCheckpoint.morrisVal α k - ((m + 1 : ℕ) : ℝ)| ≤ ε * ((m + 1 : ℕ) : ℝ) := by
          simpa [hmR] using hgood_end
        rw [hm]
        unfold morrisSurvive
        exact ite_eq_right hbad_end
      rw [hdead_end]
      linarith [hc_prod, hstay]
  have hsum :
      surviveProb α ε (T + L) ≤
        (∑ k ∈ Finset.range (T + L + 1), νL k) -
        c * ∑ k ∈ Finset.range (T + L + 1), morrisSurvive α ε T k := by
    unfold surviveProb
    calc
      ∑ k ∈ Finset.range (T + L + 1), morrisSurvive α ε (T + L) k
          ≤ ∑ k ∈ Finset.range (T + L + 1), (νL k - c * morrisSurvive α ε T k) :=
            Finset.sum_le_sum fun k _ => hpoint k
      _ = (∑ k ∈ Finset.range (T + L + 1), νL k) -
            (∑ k ∈ Finset.range (T + L + 1), c * morrisSurvive α ε T k) :=
          Finset.sum_sub_distrib _ _
      _ = (∑ k ∈ Finset.range (T + L + 1), νL k) -
            c * ∑ k ∈ Finset.range (T + L + 1), morrisSurvive α ε T k := by
          rw [← Finset.mul_sum]
  have hν_sum : ∑ k ∈ Finset.range (T + L + 1), νL k = surviveProb α ε T := by
    unfold surviveProb νL
    exact morrisStepDist_iter_sum (morrisSurvive α ε T) T (morrisSurvive_support T) L
  have hT_ext : ∑ k ∈ Finset.range (T + L + 1), morrisSurvive α ε T k = surviveProb α ε T := by
    unfold surviveProb
    symm
    apply Finset.sum_subset (Finset.range_mono (by omega : T + 1 ≤ T + L + 1))
    intro k hk hnot
    have hkT : T < k := by
      simp only [Finset.mem_range] at hk hnot
      omega
    exact morrisSurvive_support T k hkT
  rw [hν_sum, hT_ext] at hsum
  linarith

/-- Adaptive stopping failure: for every `α ∈ (0, 1/2]`, `ε ∈ (0, 1)`, and target
survival mass `γ > 0`, there exists a horizon `T` where survival probability drops `≤ γ`,
so adaptive stopping fails with probability `≥ 1 - γ`. -/
theorem morris_adaptive_stopping_collapse {α ε γ : ℝ}
    (hα0 : 0 < α) (hα1 : α ≤ 1 / 2) (hε0 : 0 < ε) (hε1 : ε < 1) (hγ : 0 < γ) :
    ∃ T : ℕ, surviveProb α ε T ≤ γ := by
  let c := Real.exp (-2 * (3 * ε / (α * (1 - ε) ^ 2)))
  have hc0 : 0 < c := Real.exp_pos _
  have hc1 : c ≤ 1 := by
    dsimp only [c]
    rw [Real.exp_le_one_iff]
    have h1ε : 0 < 1 - ε := sub_pos.mpr hε1
    have : 0 ≤ 3 * ε / (α * (1 - ε) ^ 2) := by positivity
    linarith
  have hbase_lt1 : 1 - c < 1 := by linarith
  have hbase_nonneg : 0 ≤ 1 - c := by linarith
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one hbase_nonneg hbase_lt1).eventually_lt_const hγ)
  let T₀ := max (Nat.ceil (2 / ε) + 1) (Nat.ceil (2 / (α * (1 - ε))) + 1)
  have step_n : ∀ n : ℕ, ∃ T : ℕ, T₀ ≤ T ∧ surviveProb α ε T ≤ (1 - c) ^ n := by
    intro n
    induction n with
    | zero =>
      refine ⟨T₀, le_rfl, ?_⟩
      have hmono : ∀ t : ℕ, surviveProb α ε (t + 1) ≤ surviveProb α ε t := by
        intro t
        have hstep (k : ℕ) : morrisSurvive α ε (t + 1) k ≤
            morrisStepDist α (morrisSurvive α ε t) k := by
          simpa using morrisSurvive_le_iter hα0 t 1 k
        have hsum1 : surviveProb α ε (t + 1) ≤
            ∑ k ∈ Finset.range (t + 2), morrisStepDist α (morrisSurvive α ε t) k :=
          Finset.sum_le_sum fun k _ => hstep k
        rwa [morrisStepDist_sum _ t (morrisSurvive_support t)] at hsum1
      have hchain_le : ∀ t : ℕ, surviveProb α ε t ≤ surviveProb α ε 0 := by
        intro t
        induction t with
        | zero => exact le_rfl
        | succ t ih => exact (hmono t).trans ih
      have h0 : surviveProb α ε 0 = 1 := by simp [surviveProb, morrisSurvive]
      simpa [h0] using hchain_le T₀
    | succ n ih =>
      obtain ⟨T, hTT₀, hTs⟩ := ih
      let L := Nat.ceil (2 * ε / (1 - ε) * (T : ℝ)) + 1
      have hT1 : Nat.ceil (2 / ε) + 1 ≤ T := (le_max_left ..).trans hTT₀
      have hT2 : Nat.ceil (2 / (α * (1 - ε))) + 1 ≤ T := (le_max_right ..).trans hTT₀
      have hcon := morris_epoch_contraction hα0 hα1 hε0 hε1 hT1 hT2
      refine ⟨T + L, Nat.le_trans hTT₀ (Nat.le_add_right T L), ?_⟩
      calc
        surviveProb α ε (T + L) ≤ (1 - c) * surviveProb α ε T := hcon
        _ ≤ (1 - c) * (1 - c) ^ n := mul_le_mul_of_nonneg_left hTs hbase_nonneg
        _ = (1 - c) ^ (n + 1) := by rw [pow_succ']
  obtain ⟨T, _, hTs⟩ := step_n N
  exact ⟨T, hTs.trans (hN N le_rfl).le⟩

/-- If every fixed prefix has a fixed extension losing at least a fraction p of
the surviving paths, some finite input has survival below any positive target.
The extension depends on the prefix, never on the realized random path. -/
theorem fixed_word_amplification {U : Type} (survival : List U → ℝ)
    (hinit : survival [] ≤ 1) {p : ℝ} (hp : 0 < p) (hp1 : p ≤ 1)
    (extend : ∀ w, ∃ x, survival (w ++ x) ≤ (1 - p) * survival w)
    {γ : ℝ} (hγ : 0 < γ) : ∃ w, survival w < γ := by
  have hbase : 0 ≤ 1 - p := sub_nonneg.mpr hp1
  have decay : ∀ n : ℕ, ∃ w, survival w ≤ (1 - p) ^ n := by
    intro n
    induction n with
    | zero => exact ⟨[], by simpa using hinit⟩
    | succ n ih =>
      obtain ⟨w, hw⟩ := ih
      obtain ⟨x, hx⟩ := extend w
      exact ⟨w ++ x, hx.trans (by rw [pow_succ']; exact mul_le_mul_of_nonneg_left hw hbase)⟩
  obtain ⟨n, hn⟩ := ((tendsto_pow_atTop_nhds_zero_of_lt_one hbase
    (show 1 - p < 1 by linarith)).eventually_lt_const hγ).exists
  obtain ⟨w, hw⟩ := decay n
  exact ⟨w, hw.trans_lt hn⟩

/-- A nonzero difference polynomial of two 32-bit blocks fools at most 31 seeds. -/
theorem fingerprint_bad_seeds {F : Type} [Field F] [Fintype F]
    (f : Polynomial F) (hne : f ≠ 0) (hdeg : f.natDegree ≤ 31) :
    (Finset.univ.filter fun a : F => f.eval a = 0).card ≤ 31 := by
  apply le_trans _ hdeg
  apply Polynomial.card_le_degree_of_subset_roots
  intro a ha
  exact (Polynomial.mem_roots hne).mpr (Finset.mem_filter.mp ha).2

example : 66 * 257 ^ 2 < (2 : ℕ) ^ 32 ∧ 31 * 8 < (257 : ℕ) := by decide

#print axioms fingerprint_bad_seeds
#print axioms fixed_word_amplification

end
end RandomizedLower
