import CausalCore
import AgeLadder
import RCMinimax
import RCFull
import PowerLawFilter

/-!
# Randomized checkpoints breaking deterministic causal memory barriers

Defines discrete probabilistic finite-state checkpoints and proves two
exponential separations over deterministic algorithms:
1. `rc_randomized_autonomous_upper`: A clock-free autonomous RC predictor using
   a Morris approximate age counter achieves `O_{l,h}((1/η) log log(1/δ))` states,
   exponentially beating the deterministic autonomous `Ω_{l,h}(log(1/δ))` lower bound.
2. `powerlaw_randomized_clocked_upper`: A clocked transported sketch storing idempotent
   `max`-of-`Geom(1/2)` registers per power-mesh bucket achieves
   `O_{a,b}(log(1/η) + (log log M)^2)` bits, exponentially beating the deterministic
   narrow-spread ROBP collision lower bound `Ω_{a,b}((1 - (b - a)) log M)` bits.
-/

namespace RandomizedCheckpoint
noncomputable section
open Classical

/-! ## Discrete randomized checkpoint machines -/

structure RandMachine (C S U Y : Type) [Fintype S] where
  init : S → ℝ
  init_nonneg : ∀ s, 0 ≤ init s
  init_sum : ∑ s : S, init s = 1
  step : C → S → U → S → ℝ
  step_nonneg : ∀ c s u s', 0 ≤ step c s u s'
  step_sum : ∀ c s u, ∑ s' : S, step c s u s' = 1
  read : C → S → Y

abbrev RandAutonomous (S U Y : Type) [Fintype S] := RandMachine Unit S U Y
abbrev RandPeriodic (P : ℕ) (S U Y : Type) [Fintype S] := RandMachine (Fin P) S U Y
abbrev RandClocked (S U Y : Type) [Fintype S] := RandMachine ℕ S U Y

def advanceDist {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y)
    (c : C) (u : U) (μ : S → ℝ) (s' : S) : ℝ :=
  ∑ s : S, μ s * A.step c s u s'

def runDist {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y) (clock : ℕ → C) :
    ℕ → (S → ℝ) → List U → S → ℝ
  | _, μ, [] => μ
  | t, μ, u :: us => runDist A clock (t + 1) (advanceDist A (clock t) u μ) us

theorem runDist_append {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y)
    (clock : ℕ → C) (t : ℕ) (μ : S → ℝ) (v w : List U) :
    runDist A clock t μ (v ++ w) = runDist A clock (t + v.length) (runDist A clock t μ v) w := by
  induction v generalizing t μ with
  | nil => simp [runDist]
  | cons u us ih =>
    simpa only [List.cons_append, runDist, List.length_cons, Nat.add_right_comm, Nat.add_assoc,
      Nat.add_comm 1 us.length] using ih (t + 1) (advanceDist A (clock t) u μ)

theorem advanceDist_nonneg {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y)
    (c : C) (u : U) {μ : S → ℝ} (hμ : ∀ s, 0 ≤ μ s) (s' : S) :
    0 ≤ advanceDist A c u μ s' :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hμ s) (A.step_nonneg c s u s')

theorem advanceDist_sum {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y)
    (c : C) (u : U) {μ : S → ℝ} (hsum : ∑ s : S, μ s = 1) :
    ∑ s' : S, advanceDist A c u μ s' = 1 := by
  unfold advanceDist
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

theorem runDist_nonneg {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y)
    (clock : ℕ → C) (t : ℕ) {μ : S → ℝ} (hμ : ∀ s, 0 ≤ μ s) (w : List U) (s : S) :
    0 ≤ runDist A clock t μ w s := by
  induction w generalizing t μ with
  | nil => exact hμ s
  | cons u us ih => exact ih (t + 1) (advanceDist_nonneg A (clock t) u hμ)

theorem runDist_sum {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y)
    (clock : ℕ → C) (t : ℕ) {μ : S → ℝ} (hsum : ∑ s : S, μ s = 1) (w : List U) :
    ∑ s : S, runDist A clock t μ w s = 1 := by
  induction w generalizing t μ with
  | nil => exact hsum
  | cons u us ih => exact ih (t + 1) (advanceDist_sum A (clock t) u hsum)

def failProb {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y) (clock : ℕ → C)
    (ok : List U → Y → Prop) (w : List U) : ℝ :=
  ∑ s : S, if ok w (A.read (clock w.length) s) then 0 else runDist A clock 0 A.init w s

def RandSafe {C S U Y : Type} [Fintype S] (A : RandMachine C S U Y) (clock : ℕ → C)
    (ok : List U → Y → Prop) (η : ℝ) : Prop :=
  ∀ w, failProb A clock ok w ≤ η

def randRecode {C S S' U Y : Type} [Fintype S] [Fintype S']
    (A : RandMachine C S U Y) (e : S ≃ S') : RandMachine C S' U Y where
  init s' := A.init (e.symm s')
  init_nonneg s' := A.init_nonneg (e.symm s')
  init_sum := by simpa using Fintype.sum_equiv e.symm _ A.init (fun _ => rfl) |>.trans A.init_sum
  step c s' u t' := A.step c (e.symm s') u (e.symm t')
  step_nonneg c s' u t' := A.step_nonneg c (e.symm s') u (e.symm t')
  step_sum c s' u := by
    simpa using Fintype.sum_equiv e.symm _ (A.step c (e.symm s') u) (fun _ => rfl) |>.trans
      (A.step_sum c (e.symm s') u)
  read c s' := A.read c (e.symm s')

theorem failProb_randRecode {C S S' U Y : Type} [Fintype S] [Fintype S']
    (A : RandMachine C S U Y) (e : S ≃ S') (clock : ℕ → C) (ok : List U → Y → Prop)
    (w : List U) :
    failProb (randRecode A e) clock ok w = failProb A clock ok w := by
  have hrun (t : ℕ) (μ : S → ℝ) (v : List U) (s' : S') :
      runDist (randRecode A e) clock t (fun x => μ (e.symm x)) v s' =
      runDist A clock t μ v (e.symm s') := by
    induction v generalizing t μ s' with
    | nil => rfl
    | cons u us ih =>
      have hadv (y : S') :
          advanceDist (randRecode A e) (clock t) u (fun x => μ (e.symm x)) y =
          advanceDist A (clock t) u μ (e.symm y) := by
        unfold advanceDist
        exact Fintype.sum_equiv e.symm _ (fun x => μ x * A.step (clock t) x u (e.symm y))
          (fun _ => rfl)
      have hfun : advanceDist (randRecode A e) (clock t) u (fun x => μ (e.symm x)) =
          fun y => advanceDist A (clock t) u μ (e.symm y) := funext hadv
      rw [runDist, hfun]
      exact ih (t + 1) _ s'
  unfold failProb
  have h1 : ∀ s' : S', runDist (randRecode A e) clock 0 (randRecode A e).init w s' =
      runDist A clock 0 A.init w (e.symm s') := fun s' => hrun 0 A.init w s'
  simp_rw [h1]
  exact Fintype.sum_equiv e.symm
    (fun s' => if ok w (A.read (clock w.length) (e.symm s')) then 0
      else runDist A clock 0 A.init w (e.symm s'))
    (fun s => if ok w (A.read (clock w.length) s) then 0
      else runDist A clock 0 A.init w s)
    (fun _ => rfl)

def randPeriodic_to_clocked {P : ℕ} [NeZero P] {S U Y : Type} [Fintype S]
    (A : RandPeriodic P S U Y) : RandClocked S U Y where
  init := A.init
  init_nonneg := A.init_nonneg
  init_sum := A.init_sum
  step t := A.step (Checkpoint.phase P t)
  step_nonneg t := A.step_nonneg (Checkpoint.phase P t)
  step_sum t := A.step_sum (Checkpoint.phase P t)
  read t := A.read (Checkpoint.phase P t)

theorem failProb_periodic_to_clocked {P : ℕ} [NeZero P] {S U Y : Type} [Fintype S]
    (A : RandPeriodic P S U Y) (ok : List U → Y → Prop) (w : List U) :
    failProb (randPeriodic_to_clocked A) id ok w = failProb A (Checkpoint.phase P) ok w := by
  have hrun (t : ℕ) (μ : S → ℝ) (v : List U) :
      runDist (randPeriodic_to_clocked A) id t μ v = runDist A (Checkpoint.phase P) t μ v := by
    induction v generalizing t μ with
    | nil => rfl
    | cons u us ih =>
      simp only [runDist]
      exact ih (t + 1) _
  unfold failProb
  simp only [id_eq]
  rw [hrun]
  rfl

/-! ## Part A: Morris approximate age counter and randomized autonomous RC -/

def morrisVal (α : ℝ) (k : ℕ) : ℝ := ((1 + α) ^ k - 1) / α

def pUp (α : ℝ) (k : ℕ) : ℝ := (1 + α) ^ (-(k : ℤ))

private theorem pUp_unit {α : ℝ} (hα : 0 < α) (k : ℕ) : pUp α k ∈ Set.Icc (0 : ℝ) 1 := by
  unfold pUp
  rw [zpow_neg, zpow_natCast]
  have h1 : (1 : ℝ) ≤ (1 + α) ^ k := one_le_pow₀ (by linarith)
  exact ⟨by positivity, inv_le_one_of_one_le₀ h1⟩

private theorem morrisVal_diff {α : ℝ} (hα : 0 < α) (k : ℕ) :
    morrisVal α (k + 1) - morrisVal α k = (1 + α) ^ k := by
  unfold morrisVal
  rw [pow_succ']
  field_simp [hα.ne']
  ring

private theorem morrisVal_sq_step {α : ℝ} (hα : 0 < α) (k : ℕ) :
    pUp α k * (morrisVal α (k + 1) ^ 2 - morrisVal α k ^ 2) =
      (2 + α) * morrisVal α k + 1 := by
  have h1 := morrisVal_diff hα k
  have hsum : morrisVal α (k + 1) + morrisVal α k = 2 * morrisVal α k + (1 + α) ^ k := by linarith
  have hsq : morrisVal α (k + 1) ^ 2 - morrisVal α k ^ 2 =
      (1 + α) ^ k * (2 * morrisVal α k + (1 + α) ^ k) := by
    calc
      morrisVal α (k + 1) ^ 2 - morrisVal α k ^ 2
          = (morrisVal α (k + 1) - morrisVal α k) * (morrisVal α (k + 1) + morrisVal α k) := by ring
      _ = (1 + α) ^ k * (2 * morrisVal α k + (1 + α) ^ k) := by rw [h1, hsum]
  have hinv : pUp α k * (1 + α) ^ k = 1 := by
    unfold pUp
    rw [zpow_neg, zpow_natCast, inv_mul_cancel₀ (pow_pos (by linarith : 0 < 1 + α) k).ne']
  have hpk : (1 + α) ^ k = α * morrisVal α k + 1 := by
    unfold morrisVal
    field_simp [hα.ne']
    ring
  rw [hsq, ← mul_assoc, hinv, one_mul, hpk]
  ring

def morrisUncapped (α : ℝ) : ℕ → ℕ → ℝ
  | 0, k => if k = 0 then 1 else 0
  | m + 1, k =>
      morrisUncapped α m k * (1 - pUp α k) +
        if k = 0 then 0 else morrisUncapped α m (k - 1) * pUp α (k - 1)

private theorem morrisUncapped_succ (α : ℝ) (m k : ℕ) :
    morrisUncapped α (m + 1) k =
      morrisUncapped α m k * (1 - pUp α k) +
        if k = 0 then 0 else morrisUncapped α m (k - 1) * pUp α (k - 1) := rfl

private theorem morrisUncapped_support {α : ℝ} :
    ∀ m k, m < k → morrisUncapped α m k = 0
  | 0, k, hk => by simp [morrisUncapped, show k ≠ 0 by omega]
  | m + 1, k, hk => by
    rw [morrisUncapped_succ]
    have h1 : morrisUncapped α m k = 0 := morrisUncapped_support m k (by omega)
    have h2 : (if k = 0 then (0 : ℝ) else morrisUncapped α m (k - 1) * pUp α (k - 1)) = 0 := by
      by_cases hk0 : k = 0
      · simp [hk0]
      · simp [hk0, morrisUncapped_support m (k - 1) (by omega)]
    rw [h1, h2]
    ring

private theorem morrisUncapped_nonneg {α : ℝ} (hα : 0 < α) :
    ∀ m k, 0 ≤ morrisUncapped α m k
  | 0, k => by unfold morrisUncapped; split <;> norm_num
  | m + 1, k => by
    rw [morrisUncapped_succ]
    have ihm := morrisUncapped_nonneg hα m k
    have hp := pUp_unit hα k
    have h1 : 0 ≤ morrisUncapped α m k * (1 - pUp α k) := mul_nonneg ihm (sub_nonneg.mpr hp.2)
    have h2 : 0 ≤ if k = 0 then (0 : ℝ) else morrisUncapped α m (k - 1) * pUp α (k - 1) := by
      split
      · exact le_rfl
      · exact mul_nonneg (morrisUncapped_nonneg hα m (k - 1)) (pUp_unit hα (k - 1)).1
    exact add_nonneg h1 h2

private theorem morrisUncapped_weighted_sum {α : ℝ} (f : ℕ → ℝ) (m : ℕ) :
    ∑ k ∈ Finset.range (m + 2), morrisUncapped α (m + 1) k * f k =
      ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k *
        ((1 - pUp α k) * f k + pUp α k * f (k + 1)) := by
  have hsplit :
      ∑ k ∈ Finset.range (m + 2), morrisUncapped α (m + 1) k * f k =
      ∑ k ∈ Finset.range (m + 2), morrisUncapped α m k * (1 - pUp α k) * f k +
      ∑ k ∈ Finset.range (m + 2),
        (if k = 0 then (0 : ℝ) else morrisUncapped α m (k - 1) * pUp α (k - 1)) * f k := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [morrisUncapped_succ]
    ring
  have h1 :
      ∑ k ∈ Finset.range (m + 2), morrisUncapped α m k * (1 - pUp α k) * f k =
      ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * (1 - pUp α k) * f k := by
    rw [Finset.sum_range_succ, morrisUncapped_support m (m + 1) (Nat.lt_succ_self m)]
    ring
  have h2 :
      ∑ k ∈ Finset.range (m + 2),
        (if k = 0 then (0 : ℝ) else morrisUncapped α m (k - 1) * pUp α (k - 1)) * f k =
      ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * pUp α k * f (k + 1) := by
    rw [Finset.sum_range_succ']
    simp
  rw [hsplit, h1, h2, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => by ring

private theorem morrisUncapped_sum {α : ℝ} :
    ∀ m, ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k = 1
  | 0 => by simp [morrisUncapped]
  | m + 1 => by
    have hs := morrisUncapped_weighted_sum (α := α) (fun _ => (1 : ℝ)) m
    simp only [mul_one] at hs
    exact hs.trans (by
      calc
        ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * (1 - pUp α k + pUp α k)
            = ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k := by
              refine Finset.sum_congr rfl fun k _ => by ring
        _ = 1 := morrisUncapped_sum m)

private theorem morrisUncapped_mean {α : ℝ} (hα : 0 < α) :
    ∀ m, ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * morrisVal α k = (m : ℝ)
  | 0 => by simp [morrisUncapped, morrisVal]
  | m + 1 => by
    have hs := morrisUncapped_weighted_sum (α := α) (morrisVal α) m
    rw [hs]
    have hstep :
        (∑ k ∈ Finset.range (m + 1), morrisUncapped α m k *
          ((1 - pUp α k) * morrisVal α k + pUp α k * morrisVal α (k + 1))) =
        ∑ k ∈ Finset.range (m + 1), (morrisUncapped α m k * morrisVal α k + morrisUncapped α m k) := by
      refine Finset.sum_congr rfl fun k _ => ?_
      have hd := morrisVal_diff hα k
      have hinv : pUp α k * (1 + α) ^ k = 1 := by
        unfold pUp
        rw [zpow_neg, zpow_natCast, inv_mul_cancel₀ (pow_pos (by linarith : 0 < 1 + α) k).ne']
      calc
        morrisUncapped α m k * ((1 - pUp α k) * morrisVal α k + pUp α k * morrisVal α (k + 1))
            = morrisUncapped α m k * (morrisVal α k + pUp α k * (morrisVal α (k + 1) - morrisVal α k)) := by
              ring
        _ = morrisUncapped α m k * (morrisVal α k + pUp α k * (1 + α) ^ k) := by rw [hd]
        _ = morrisUncapped α m k * morrisVal α k + morrisUncapped α m k := by
              rw [hinv]; ring
    rw [hstep, Finset.sum_add_distrib, morrisUncapped_mean hα m, morrisUncapped_sum]
    push_cast
    ring

private theorem morrisUncapped_second {α : ℝ} (hα : 0 < α) :
    ∀ m, ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * morrisVal α k ^ 2 =
      (m : ℝ) ^ 2 + (α / 2) * ((m : ℝ) * ((m : ℝ) - 1))
  | 0 => by simp [morrisUncapped, morrisVal]
  | m + 1 => by
    have hs := morrisUncapped_weighted_sum (α := α) (fun k => morrisVal α k ^ 2) m
    rw [hs]
    have hstep :
        (∑ k ∈ Finset.range (m + 1), morrisUncapped α m k *
          ((1 - pUp α k) * morrisVal α k ^ 2 + pUp α k * morrisVal α (k + 1) ^ 2)) =
        ∑ k ∈ Finset.range (m + 1),
          (morrisUncapped α m k * morrisVal α k ^ 2 +
            (2 + α) * (morrisUncapped α m k * morrisVal α k) + morrisUncapped α m k) := by
      refine Finset.sum_congr rfl fun k _ => ?_
      have hsq := morrisVal_sq_step hα k
      calc
        morrisUncapped α m k * ((1 - pUp α k) * morrisVal α k ^ 2 + pUp α k * morrisVal α (k + 1) ^ 2)
            = morrisUncapped α m k *
                (morrisVal α k ^ 2 + pUp α k * (morrisVal α (k + 1) ^ 2 - morrisVal α k ^ 2)) := by
              ring
        _ = morrisUncapped α m k * (morrisVal α k ^ 2 + ((2 + α) * morrisVal α k + 1)) := by rw [hsq]
        _ = morrisUncapped α m k * morrisVal α k ^ 2 +
              (2 + α) * (morrisUncapped α m k * morrisVal α k) + morrisUncapped α m k := by ring
    rw [hstep, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
      morrisUncapped_second hα m, morrisUncapped_mean hα m, morrisUncapped_sum]
    push_cast
    ring

theorem morris_chebyshev {α ε : ℝ} (hα : 0 < α) (hε : 0 < ε) (m : ℕ) :
    ∑ k ∈ Finset.range (m + 1),
      (if ε * (m : ℝ) < |morrisVal α k - (m : ℝ)| then morrisUncapped α m k else 0) ≤
    α / (2 * ε ^ 2) := by
  by_cases hm : m = 0
  · subst hm
    simp [morrisUncapped, morrisVal]
    positivity
  have hmp : (0 : ℝ) < m := by exact_mod_cast Nat.pos_of_ne_zero hm
  have hvar :
      ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * (morrisVal α k - (m : ℝ)) ^ 2 =
      (α / 2) * ((m : ℝ) * ((m : ℝ) - 1)) := by
    have hsplit :
        ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * (morrisVal α k - (m : ℝ)) ^ 2 =
        ∑ k ∈ Finset.range (m + 1),
          (morrisUncapped α m k * morrisVal α k ^ 2 -
            2 * (m : ℝ) * (morrisUncapped α m k * morrisVal α k) +
            (m : ℝ) ^ 2 * morrisUncapped α m k) := by
      refine Finset.sum_congr rfl fun k _ => by ring
    rw [hsplit, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      morrisUncapped_second hα m, morrisUncapped_mean hα m, morrisUncapped_sum]
    ring
  have hvar_le :
      ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * (morrisVal α k - (m : ℝ)) ^ 2 ≤
      (α / 2) * (m : ℝ) ^ 2 := by
    rw [hvar]
    have hm1 : (m : ℝ) * ((m : ℝ) - 1) ≤ (m : ℝ) ^ 2 := by nlinarith
    exact mul_le_mul_of_nonneg_left hm1 (by positivity)
  have hind :
      ∑ k ∈ Finset.range (m + 1),
        (ε * (m : ℝ)) ^ 2 *
          (if ε * (m : ℝ) < |morrisVal α k - (m : ℝ)| then morrisUncapped α m k else 0) ≤
      ∑ k ∈ Finset.range (m + 1), morrisUncapped α m k * (morrisVal α k - (m : ℝ)) ^ 2 := by
    refine Finset.sum_le_sum fun k _ => ?_
    have hμ := morrisUncapped_nonneg hα m k
    split
    next hbad =>
      have hsq : (ε * (m : ℝ)) ^ 2 ≤ |morrisVal α k - (m : ℝ)| ^ 2 := by
        nlinarith [mul_pos hε hmp, hbad]
      rw [sq_abs] at hsq
      nlinarith [mul_le_mul_of_nonneg_left hsq hμ]
    next =>
      simp only [mul_zero]
      exact mul_nonneg hμ (sq_nonneg _)
  rw [← Finset.mul_sum] at hind
  have hden : 0 < (ε * (m : ℝ)) ^ 2 := sq_pos_of_pos (mul_pos hε hmp)
  have hres := le_trans hind hvar_le
  rw [← le_div_iff₀' hden] at hres
  refine hres.trans_eq ?_
  field_simp [hε.ne', hmp.ne']

def morrisMarkStep (α : ℝ) (R : ℕ) (k k' : Fin (R + 1)) : ℝ :=
  if k.val < R then
    if k'.val = k.val then 1 - pUp α k.val
    else if k'.val = k.val + 1 then pUp α k.val
    else 0
  else if k'.val = R then 1 else 0

private theorem morrisMarkStep_nonneg {α : ℝ} (hα : 0 < α) (R : ℕ) (k k' : Fin (R + 1)) :
    0 ≤ morrisMarkStep α R k k' := by
  unfold morrisMarkStep
  split
  · have hp := pUp_unit hα k.val
    split
    · exact sub_nonneg.mpr hp.2
    · split <;> [exact hp.1; exact le_rfl]
  · split <;> norm_num

private theorem morrisMarkStep_sum (α : ℝ) (R : ℕ) (k : Fin (R + 1)) :
    ∑ k' : Fin (R + 1), morrisMarkStep α R k k' = 1 := by
  unfold morrisMarkStep
  by_cases hlt : k.val < R
  · let k0 : Fin (R + 1) := k
    let k1 : Fin (R + 1) := ⟨k.val + 1, by omega⟩
    have hsplit : ∀ k' : Fin (R + 1),
        (if k.val < R then
          if k'.val = k.val then 1 - pUp α k.val
          else if k'.val = k.val + 1 then pUp α k.val
          else 0
        else if k'.val = R then 1 else 0) =
        (if k' = k0 then 1 - pUp α k.val else 0) + (if k' = k1 then pUp α k.val else 0) := by
      intro k'
      simp only [hlt, ite_true]
      by_cases h1 : k' = k0
      · subst h1
        have hnv : k0.val ≠ k0.val + 1 := by omega
        have hne' : k0 ≠ k1 := fun h => hnv (by simpa [k0, k1] using congrArg Fin.val h)
        simp [k0, k1, hne']
      · by_cases h2 : k' = k1
        · subst h2
          have hnv : k.val + 1 ≠ k.val := by omega
          simp [k0, k1, h1]
        · have hv1 : k'.val ≠ k.val := fun h => h1 (Fin.ext h)
          have hv2 : k'.val ≠ k.val + 1 := fun h => h2 (Fin.ext h)
          simp [hv1, hv2, h1, h2]
    simp_rw [hsplit, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring
  · let kR : Fin (R + 1) := ⟨R, Nat.lt_succ_self R⟩
    have heq : ∀ k' : Fin (R + 1),
        (if k.val < R then
          if k'.val = k.val then 1 - pUp α k.val
          else if k'.val = k.val + 1 then pUp α k.val
          else 0
        else if k'.val = R then (1 : ℝ) else 0) = if k' = kR then 1 else 0 := by
      intro k'
      simp only [hlt, ite_false]
      by_cases h : k' = kR
      · subst h; simp [kR]
      · simp [h, show k'.val ≠ R from fun hv => h (Fin.ext hv)]
    simp_rw [heq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

def morrisCapped (α : ℝ) (R : ℕ) : ℕ → Fin (R + 1) → ℝ
  | 0, k => if k.val = 0 then 1 else 0
  | m + 1, k' => ∑ k : Fin (R + 1), morrisCapped α R m k * morrisMarkStep α R k k'

theorem morrisCapped_coupling {α : ℝ} (R : ℕ) (hR : 0 < R) :
    ∀ m (k : Fin (R + 1)),
      morrisCapped α R m k =
        if k.val < R then morrisUncapped α m k.val
        else ∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j else 0
  | 0, k => by
    unfold morrisCapped morrisUncapped
    by_cases hlt : k.val < R
    · simp [hlt]
    · simp only [hlt, ite_false]
      have hkR : k.val = R := by omega
      simp [hkR, hR.ne']
  | m + 1, k' => by
    have ih := @morrisCapped_coupling α R hR m
    unfold morrisCapped
    simp_rw [ih]
    by_cases hk' : k'.val < R
    · simp only [hk', ite_true]
      have hterm : ∀ k : Fin (R + 1),
          (if k.val < R then morrisUncapped α m k.val else
            ∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j else 0) *
            morrisMarkStep α R k k' =
          (if k = k' then morrisUncapped α m k'.val * (1 - pUp α k'.val) else 0) +
          (if hk0 : k'.val = 0 then 0 else
            if k = ⟨k'.val - 1, by omega⟩ then morrisUncapped α m (k'.val - 1) * pUp α (k'.val - 1)
            else 0) := by
        intro k
        unfold morrisMarkStep
        by_cases hk : k.val < R
        · simp only [hk, ite_true]
          by_cases heq1 : k = k'
          · subst heq1
            simp only [ite_true]
            by_cases hk0 : k.val = 0
            · simp [hk0]
            · have hne_k : k ≠ ⟨k.val - 1, by omega⟩ := Fin.ne_of_val_ne (by dsimp; omega)
              simp [hk0, hne_k]
          · have hv1 : k'.val ≠ k.val := fun h => heq1 (Fin.ext h.symm)
            by_cases hk0 : k'.val = 0
            · have h0k : (0 : ℕ) ≠ k.val := by omega
              have h0s : (0 : ℕ) ≠ k.val + 1 := by omega
              simp only [hk0, h0k, h0s, ite_false, mul_zero, heq1, dite_true, add_zero]
            · simp only [heq1, ite_false, zero_add, hk0, dite_false]
              by_cases heq2 : k = ⟨k'.val - 1, by omega⟩
              · rw [heq2]
                have hne1 : k'.val ≠ (⟨k'.val - 1, by omega⟩ : Fin (R + 1)).val := by dsimp; omega
                have hsuc : k'.val = (⟨k'.val - 1, by omega⟩ : Fin (R + 1)).val + 1 := by dsimp; omega
                simp only [hne1, ← hsuc]
                rfl
              · have hv2 : k'.val ≠ k.val + 1 := fun h => heq2 (Fin.ext (by dsimp; omega))
                simp only [hv1, ite_false, hv2, mul_zero, heq2]
        · have hkR : k.val = R := by omega
          have hne1 : k ≠ k' := Fin.ne_of_val_ne (by omega)
          have hneR : k'.val ≠ R := by omega
          simp only [hk, hneR, ite_false, mul_zero, hne1, zero_add]
          by_cases hk0 : k'.val = 0
          · simp [hk0]
          · have hne2 : k ≠ ⟨k'.val - 1, by omega⟩ := Fin.ne_of_val_ne (by dsimp; omega)
            simp [hk0, hne2]
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      by_cases hk0 : k'.val = 0
      · simp [hk0, morrisUncapped]
      · simp [hk0, morrisUncapped]
    · have hkR : k'.val = R := by omega
      simp only [hk', ite_false]
      let kTop : Fin (R + 1) := ⟨R, Nat.lt_succ_self R⟩
      let kPrev : Fin (R + 1) := ⟨R - 1, by omega⟩
      have hterm : ∀ k : Fin (R + 1),
          (if k.val < R then morrisUncapped α m k.val else
            ∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j else 0) *
            morrisMarkStep α R k k' =
          (if k = kTop then ∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j else 0 else 0) +
          (if k = kPrev then morrisUncapped α m (R - 1) * pUp α (R - 1) else 0) := by
        intro k
        unfold morrisMarkStep
        by_cases hk : k.val < R
        · have hneTop : k ≠ kTop := Fin.ne_of_val_ne (by simp [kTop]; omega)
          have hv1 : k'.val ≠ k.val := by omega
          simp only [hk, ite_true, hv1, ite_false, hneTop, zero_add]
          by_cases heq : k = kPrev
          · subst heq
            have hsuc : R = (R - 1) + 1 := by omega
            simp [kPrev, hkR, ← hsuc]
          · have hv2 : k'.val ≠ k.val + 1 := fun h => heq (Fin.ext (by simp [kPrev]; omega))
            simp [hv2, heq]
        · have hk_eq : k = kTop := Fin.ext (by simp [kTop]; omega)
          subst hk_eq
          have hkTop : ¬ kTop.val < R := by simp [kTop]
          have hneTopPrev : kTop ≠ kPrev := Fin.ne_of_val_ne (by simp [kTop, kPrev]; omega)
          simp only [hkTop, hkR, ite_false, ite_true, mul_one, hneTopPrev, add_zero]
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      have hrhs :
          (∑ j ∈ Finset.range (m + 2), if R ≤ j then morrisUncapped α (m + 1) j else 0) =
          (∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j * (1 - pUp α j) else 0) +
          (∑ j ∈ Finset.range (m + 2),
            if R ≤ j then (if j = 0 then 0 else morrisUncapped α m (j - 1) * pUp α (j - 1)) else 0) := by
        have h1 : ∀ j ∈ Finset.range (m + 2),
            (if R ≤ j then morrisUncapped α (m + 1) j else 0) =
            (if R ≤ j then morrisUncapped α m j * (1 - pUp α j) else 0) +
            (if R ≤ j then (if j = 0 then 0 else morrisUncapped α m (j - 1) * pUp α (j - 1)) else 0) := by
          intro j _
          by_cases hj : R ≤ j
          · simp [hj, morrisUncapped]
          · simp [hj]
        rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib]
        congr 1
        rw [Finset.sum_range_succ, morrisUncapped_support m (m + 1) (Nat.lt_succ_self m)]
        simp
      have hrhs2 :
          (∑ j ∈ Finset.range (m + 2),
            if R ≤ j then (if j = 0 then (0 : ℝ) else morrisUncapped α m (j - 1) * pUp α (j - 1)) else 0) =
          (∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j * pUp α j else 0) +
            morrisUncapped α m (R - 1) * pUp α (R - 1) := by
        rw [Finset.sum_range_succ']
        have h0 : ¬ R ≤ 0 := by omega
        simp only [h0, ite_false, add_zero, Nat.add_eq_zero_iff, one_ne_zero, and_false,
          Nat.add_sub_cancel]
        have hshift :
            (∑ j ∈ Finset.range (m + 1),
              if R ≤ j + 1 then morrisUncapped α m j * pUp α j else 0) =
            (∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j * pUp α j else 0) +
            (if R - 1 < m + 1 then morrisUncapped α m (R - 1) * pUp α (R - 1) else 0) := by
          have hsum_step : ∀ j ∈ Finset.range (m + 1),
              (if R ≤ j + 1 then morrisUncapped α m j * pUp α j else 0) =
              (if R ≤ j then morrisUncapped α m j * pUp α j else 0) +
              (if j = R - 1 then morrisUncapped α m (R - 1) * pUp α (R - 1) else 0) := by
            intro j _
            by_cases hj : j = R - 1
            · subst hj
              have hle : R ≤ R - 1 + 1 := by omega
              have hnot : ¬ R ≤ R - 1 := by omega
              simp [hle, hnot]
            · by_cases hjR : R ≤ j
              · have hle : R ≤ j + 1 := by omega
                simp [hjR, hle, hj]
              · have hnot : ¬ R ≤ j + 1 := by omega
                simp [hjR, hnot, hj]
          rw [Finset.sum_congr rfl hsum_step, Finset.sum_add_distrib]
          congr 1
          rw [Finset.sum_ite_eq']
          simp only [Finset.mem_range]
        have hdrop : (if R - 1 < m + 1 then morrisUncapped α m (R - 1) * pUp α (R - 1) else 0) =
            morrisUncapped α m (R - 1) * pUp α (R - 1) := by
          by_cases hlt' : R - 1 < m + 1
          · simp [hlt']
          · simp only [hlt', ite_false]
            rw [morrisUncapped_support m (R - 1) (by omega), zero_mul]
        rw [hshift, hdrop]
      rw [hrhs, hrhs2]
      have hcombine :
          (∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j * (1 - pUp α j) else 0) +
          (∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j * pUp α j else 0) =
          ∑ j ∈ Finset.range (m + 1), if R ≤ j then morrisUncapped α m j else 0 := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        split <;> [ring; simp]
      linarith

/-! ### Exact age-band RC machine and Morris verification -/

def ExactPast (q : Option ℕ) (z v : ℝ) : Prop :=
  match q with
  | none => v = 0
  | some d => (1 - z) * z ^ (d + 1) ≤ v ∧ v ≤ z ^ (d + 1)

def RepresentsExact (B : ℕ) (w : List Bool) (s : (Fin (B + 1) → Bool) × Bool × Option ℕ) (z : ℝ) :
    Prop :=
  ∃ x ∈ Set.Icc (0 : ℝ) 1,
    RCFull.rcEval z w = RCFull.rcEval z (RCFull.buffer s.1) + z ^ (B + 1) * x ∧
    1 - z ≤ RCFull.mass s.2.1 x ∧ ExactPast s.2.2 z (RCFull.mass (!s.2.1) x)

def detAgeRun (B : ℕ) : List Bool → (Fin (B + 1) → Bool) × Bool × Option ℕ :=
  List.foldl (fun s u =>
    let b := s.1 (Fin.last B)
    (RCFull.push u s.1, b, if b = s.2.1 then s.2.2.map Nat.succ else some 0))
    (fun _ => false, false, none)

private theorem detAgeRun_snoc (B : ℕ) (w : List Bool) (u : Bool) :
    detAgeRun B (w ++ [u]) =
      let s := detAgeRun B w
      let b := s.1 (Fin.last B)
      (RCFull.push u s.1, b, if b = s.2.1 then s.2.2.map Nat.succ else some 0) := by
  rw [detAgeRun, List.foldl_concat]

private theorem exactPast_tick {q : Option ℕ} {z v : ℝ} (hz : 0 ≤ z) (hq : ExactPast q z v) :
    ExactPast (q.map Nat.succ) z (z * v) := by
  cases q with
  | none =>
    simp only [Option.map_none, ExactPast] at hq ⊢
    rw [hq, mul_zero]
  | some d =>
    simp only [Option.map_some, ExactPast] at hq ⊢
    constructor
    · calc
        (1 - z) * z ^ (d + 1 + 1) = z * ((1 - z) * z ^ (d + 1)) := by rw [pow_succ]; ring
        _ ≤ z * v := mul_le_mul_of_nonneg_left hq.1 hz
    · calc
        z * v ≤ z * z ^ (d + 1) := mul_le_mul_of_nonneg_left hq.2 hz
        _ = z ^ (d + 1 + 1) := by rw [pow_succ]; ring

private theorem representsExact (B : ℕ) (w : List Bool) {z : ℝ} (hz : z ∈ Set.Icc (0 : ℝ) 1) :
    RepresentsExact B w (detAgeRun B w) z := by
  induction w using List.reverseRecOn with
  | nil =>
    refine ⟨0, ⟨le_rfl, zero_le_one⟩, ?_, ?_, rfl⟩
    · have hnil : RCFull.buffer (detAgeRun B ([] : List Bool)).1 = List.replicate (B + 1) false := by
        dsimp only [detAgeRun, List.foldl_nil, RCFull.buffer]
        rw [List.ofFn_const, List.reverse_replicate]
      change RCFull.rcEval z [] = RCFull.rcEval z (RCFull.buffer (detAgeRun B []).1) + z ^ (B + 1) * 0
      rw [hnil, RCFull.rcEval_nil, RCFull.rcEval_replicate, RCFull.bit]
      simp
    · simp [detAgeRun, RCFull.mass]; linarith [hz.1]
  | append_singleton w u ih =>
    obtain ⟨x, hx, heval, hlat, hold⟩ := ih
    rw [detAgeRun_snoc]
    dsimp only
    let s := detAgeRun B w
    let b := s.1 (Fin.last B)
    have mx := RCFull.mass_unit hx b
    have zpos := hz.1
    have hnext : RCFull.update z x b ∈ Set.Icc (0 : ℝ) 1 := by
      have lo := mul_nonneg zpos hx.1
      have hi := mul_le_mul_of_nonneg_left hx.2 zpos
      cases b <;> simp [RCFull.update, RCFull.bit] <;> constructor <;> linarith [hz.2]
    refine ⟨RCFull.update z x b, hnext, ?_, ?_, ?_⟩
    · have e1 := congrArg (RCFull.rcEval z) (RCFull.shift_buffer s.1 u)
      have len : (RCFull.buffer (RCFull.push u s.1)).length = B + 1 := by simp [RCFull.buffer]
      change RCFull.rcEval z (RCFull.buffer s.1 ++ [u]) =
        RCFull.rcEval z ([b] ++ RCFull.buffer (RCFull.push u s.1)) at e1
      rw [RCFull.rcEval_append z [b], len] at e1
      rw [RCFull.rcEval_snoc] at e1
      rw [RCFull.rcEval_snoc, heval]
      simp only [RCFull.rcEval, List.foldl_cons, List.foldl_nil, RCFull.update] at e1 ⊢
      nlinarith
    · rw [(RCFull.mass_step b z x).1]
      linarith [mul_nonneg zpos mx.1]
    · rw [(RCFull.mass_step b z x).2]
      by_cases hbm : b = s.2.1
      · simp only [s, b, hbm, ite_true]
        exact exactPast_tick zpos hold
      · simp only [s, b, hbm, ite_false]
        have hflip : (!b) = s.2.1 := by
          cases hb : b <;> cases hs2 : s.2.1 <;> simp_all [b, s]
        simp only [ExactPast, zero_add, pow_one]
        have hlat' : 1 - z ≤ RCFull.mass s.2.1 x := hlat
        rw [← hflip] at hlat'
        exact ⟨by linarith [mul_le_mul_of_nonneg_left hlat' zpos], by
          simpa using mul_le_mul_of_nonneg_left (RCFull.mass_unit hx (!b)).2 zpos⟩

abbrev MorrisAge (U R : ℕ) := Unit ⊕ Fin (2 * U + 1) ⊕ Fin (R + 1)

private theorem nat_interval_morris {u : ℕ} (hu : 0 < u) {mHat : ℝ} (_hm : 0 ≤ mHat) :
    let ε : ℝ := 1 / (4 * (u : ℝ))
    let nLo := Nat.floor (mHat / (1 + ε))
    let nHi := Nat.ceil (mHat / (1 - ε))
    nHi ≤ nLo + nLo / u + 3 := by
  intro ε nLo nHi
  have huR : (1 : ℝ) ≤ (u : ℝ) := by exact_mod_cast hu
  have hεp : 0 < ε := by dsimp [ε]; positivity
  have hεle : ε ≤ 1 / 4 := by
    dsimp [ε]
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  have h1m : (3 : ℝ) / 4 ≤ 1 - ε := by linarith
  have hden : 0 < 1 - ε := by linarith
  have hden2 : 0 < 1 + ε := by linarith
  have hq : mHat / (1 + ε) < (nLo : ℝ) + 1 := Nat.lt_floor_add_one _
  have hratio : (1 + ε) / (1 - ε) ≤ 1 + 2 / (3 * (u : ℝ)) := by
    rw [div_le_iff₀ hden]
    have hεid : 2 * ε = 1 / (2 * (u : ℝ)) := by dsimp [ε]; ring
    have h2u : 2 * ε / (1 - ε) ≤ 2 / (3 * (u : ℝ)) := by
      calc
        2 * ε / (1 - ε) ≤ (1 / (2 * (u : ℝ))) / ((3 : ℝ) / 4) := by
          rw [hεid]
          exact div_le_div_of_nonneg_left (by positivity) (by norm_num) h1m
        _ = 2 / (3 * (u : ℝ)) := by field_simp [show (u : ℝ) ≠ 0 by linarith]; ring
    have hmul := mul_le_mul_of_nonneg_right h2u hden.le
    rw [div_mul_cancel₀ _ hden.ne'] at hmul
    nlinarith
  have hlt : mHat / (1 - ε) < ((nLo + nLo / u + 3 : ℕ) : ℝ) := by
    have hmul1 : mHat / (1 - ε) = (mHat / (1 + ε)) * ((1 + ε) / (1 - ε)) := by
      field_simp [hden.ne', hden2.ne']
    have hmul2 : mHat / (1 - ε) ≤ ((nLo : ℝ) + 1) * (1 + 2 / (3 * (u : ℝ))) := by
      rw [hmul1]
      exact mul_le_mul hq.le hratio (div_nonneg hden2.le hden.le) (by positivity)
    have hdiv : (nLo : ℝ) < ((nLo / u + 1 : ℕ) : ℝ) * (u : ℝ) := by
      have hn : nLo < (nLo / u + 1) * u := by
        have hlt0 := Nat.lt_mul_div_succ nLo hu
        rw [Nat.mul_comm u] at hlt0
        exact hlt0
      exact_mod_cast hn
    have hdivR : (nLo : ℝ) / (u : ℝ) < (nLo / u : ℕ) + 1 := by
      rw [div_lt_iff₀ (by linarith)]
      simpa using hdiv
    have h23 : 2 / (3 * (u : ℝ)) ≤ 2 / 3 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    have hn0 : (0 : ℝ) ≤ (nLo : ℝ) := Nat.cast_nonneg nLo
    have hndiv0 : (0 : ℝ) ≤ ((nLo / u : ℕ) : ℝ) := Nat.cast_nonneg (nLo / u)
    have hterm_mul : ((nLo : ℝ) + 1) * (1 + 2 / (3 * (u : ℝ))) =
        (nLo : ℝ) + (2 / 3) * ((nLo : ℝ) / (u : ℝ)) + 1 + 2 / (3 * (u : ℝ)) := by
      field_simp [show (u : ℝ) ≠ 0 by linarith]
      ring
    have hdiv_scaled : (2 / 3 : ℝ) * ((nLo : ℝ) / (u : ℝ)) ≤ ((nLo / u : ℕ) : ℝ) + 2 / 3 := by
      nlinarith [hdivR, hndiv0]
    push_cast
    linarith [hmul2]
  exact Nat.ceil_le.mpr hlt.le

private theorem morris_band_gap (u : ℕ) (hu : 0 < u) (mHat : ℝ) (hm : 0 ≤ mHat) :
    let ε : ℝ := 1 / (4 * (u : ℝ))
    let pLo := 2 * u + 1 + Nat.floor (mHat / (1 + ε))
    let pHi := 2 * u + 1 + Nat.ceil (mHat / (1 - ε))
    pLo ≤ pHi ∧ pHi + 1 ≤ pLo + pLo / u + 2 := by
  intro ε pLo pHi
  let nLo := Nat.floor (mHat / (1 + ε))
  let nHi := Nat.ceil (mHat / (1 - ε))
  have hgap : nHi ≤ nLo + nLo / u + 3 := nat_interval_morris hu hm
  have huR : (1 : ℝ) ≤ (u : ℝ) := by exact_mod_cast hu
  have hεp : 0 < ε := by dsimp [ε]; positivity
  have hεle : ε ≤ 1 / 4 := by
    dsimp [ε]
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  have hden1 : 0 < 1 + ε := by linarith
  have hden2 : 0 < 1 - ε := by linarith
  have hle_real : mHat / (1 + ε) ≤ mHat / (1 - ε) := by
    exact div_le_div_of_nonneg_left hm hden2 (by linarith)
  have hnle : nLo ≤ nHi := by
    have h1 : (nLo : ℝ) ≤ mHat / (1 + ε) := Nat.floor_le (div_nonneg hm hden1.le)
    have h2 : mHat / (1 - ε) ≤ (nHi : ℝ) := Nat.le_ceil _
    exact_mod_cast (h1.trans (hle_real.trans h2))
  have hdiv : 2 + nLo / u ≤ (2 * u + 1 + nLo) / u := by
    have hmul : (2 + nLo / u) * u ≤ 2 * u + 1 + nLo := by
      have := Nat.div_mul_le_self nLo u
      rw [Nat.add_mul]
      omega
    exact (Nat.le_div_iff_mul_le hu).mpr hmul
  change 2 * u + 1 + nLo ≤ 2 * u + 1 + nHi ∧
    2 * u + 1 + nHi + 1 ≤ 2 * u + 1 + nLo + (2 * u + 1 + nLo) / u + 2
  omega

private theorem nat_bounds_morris {u m : ℕ} (hu : 0 < u) {mHat : ℝ} (_hm : 0 ≤ mHat)
    (hcov : |mHat - (m : ℝ)| ≤ (1 / (4 * (u : ℝ))) * (m : ℝ)) :
    let ε : ℝ := 1 / (4 * (u : ℝ))
    Nat.floor (mHat / (1 + ε)) ≤ m ∧ m ≤ Nat.ceil (mHat / (1 - ε)) := by
  intro ε
  have huR : (1 : ℝ) ≤ (u : ℝ) := by exact_mod_cast hu
  have hεle : ε ≤ 1 / 4 := by
    dsimp [ε]
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  have hεp : 0 < ε := by dsimp [ε]; positivity
  have hden1 : 0 < 1 + ε := by linarith
  have hden2 : 0 < 1 - ε := by linarith
  obtain ⟨hlo, hhi⟩ := abs_le.mp hcov
  constructor
  · exact Nat.floor_le_of_le (by
      rw [div_le_iff₀ hden1]
      linarith)
  · have hle : (m : ℝ) ≤ mHat / (1 - ε) := by
      rw [le_div_iff₀ hden2]
      linarith
    exact (Nat.ceil_natCast (R := ℝ) m).symm ▸ Nat.ceil_mono hle

def ageBand {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ) (α : ℝ)
    (age : MorrisAge C.U R) (z : ℝ) : ℝ × ℝ :=
  match age with
  | Sum.inl () => (0, 0)
  | Sum.inr (Sum.inl j) => ((1 - z) * z ^ (j.val + 1), z ^ (j.val + 1))
  | Sum.inr (Sum.inr j) =>
    if j.val = R then (0, z ^ (H + 1))
    else
      let ε : ℝ := 1 / (4 * (C.U : ℝ))
      let mHat := morrisVal α j.val
      let pLo := 2 * C.U + 1 + Nat.floor (mHat / (1 + ε))
      let pHi := 2 * C.U + 1 + Nat.ceil (mHat / (1 - ε))
      ((1 - z) * z ^ (pHi + 1), z ^ (pLo + 1))

private theorem morrisVal_nonneg {α : ℝ} (hα : 0 < α) (k : ℕ) : 0 ≤ morrisVal α k := by
  unfold morrisVal
  have h1 : (1 : ℝ) ≤ (1 + α) ^ k := one_le_pow₀ (by linarith)
  exact div_nonneg (sub_nonneg.mpr h1) hα.le

def ageGood {U : ℕ} (H R : ℕ) (α : ℝ) (q : Option ℕ) (age : MorrisAge U R) : Prop :=
  match age, q with
  | Sum.inl (), none => True
  | Sum.inr (Sum.inl j), some d => j.val = d
  | Sum.inr (Sum.inr j), some d =>
    2 * U + 1 ≤ d ∧
      if j.val = R then H ≤ d
      else
        let m : ℕ := d - (2 * U + 1)
        |morrisVal α j.val - (m : ℝ)| ≤ (1 / (4 * (U : ℝ))) * (m : ℝ)
  | _, _ => False

private theorem ageBand_covers {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) {H R : ℕ}
    {α : ℝ} (hα : 0 < α) {q : Option ℕ} {age : MorrisAge C.U R}
    (hg : ageGood H R α q age) {z v : ℝ} (hz : z ∈ Set.Icc (0 : ℝ) 1) (hex : ExactPast q z v) :
    v ∈ Set.Icc (ageBand C H R α age z).1 (ageBand C H R α age z).2 := by
  cases age with
  | inl u =>
    cases q with
    | none => simpa [ageBand, ExactPast] using hex
    | some _ => exact absurd hg id
  | inr a =>
    cases a with
    | inl j =>
      cases q with
      | none => exact absurd hg id
      | some d =>
        have hjd : j.val = d := hg
        subst hjd
        exact hex
    | inr j =>
      cases q with
      | none => exact absurd hg id
      | some d =>
        rcases hg with ⟨hd, hj⟩
        by_cases hjR : j.val = R
        · simp only [hjR, ite_true, ageBand, ExactPast] at hj hex ⊢
          have vpos : 0 ≤ v := (mul_nonneg (sub_nonneg.mpr hz.2) (pow_nonneg hz.1 _)).trans hex.1
          exact ⟨vpos, hex.2.trans (pow_le_pow_of_le_one hz.1 hz.2 (by omega))⟩
        · simp only [hjR, ite_false, ageBand, ExactPast] at hj hex ⊢
          have hm := nat_bounds_morris C.positive (morrisVal_nonneg hα j.val) hj
          set mHat := morrisVal α j.val
          set ε : ℝ := 1 / (4 * (C.U : ℝ))
          have hlo : 2 * C.U + 1 + Nat.floor (mHat / (1 + ε)) ≤ d := by omega
          have hhi : d ≤ 2 * C.U + 1 + Nat.ceil (mHat / (1 - ε)) := by omega
          exact ⟨(mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one hz.1 hz.2 (by omega))
            (sub_nonneg.mpr hz.2)).trans hex.1,
            hex.2.trans (pow_le_pow_of_le_one hz.1 hz.2 (by omega))⟩

def AgeAllowed {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ) (α : ℝ)
    (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) (z x : ℝ) : Prop :=
  x ∈ Set.Icc (0 : ℝ) 1 ∧ 1 - z ≤ RCFull.mass s.2.1 x ∧
    RCFull.mass (!s.2.1) x ∈ Set.Icc (ageBand C H R α s.2.2 z).1 (ageBand C H R α s.2.2 z).2

def ageMaxTail {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ) (α : ℝ)
    (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) (z : ℝ) : ℝ :=
  let band := ageBand C H R α s.2.2 z
  if s.2.1 then 1 - band.1 else band.2

private theorem ageBand_bounds {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ)
    {α : ℝ} (hα : 0 < α) (age : MorrisAge C.U R) {z : ℝ} (hz : z ∈ Set.Icc (0 : ℝ) 1) :
    (ageBand C H R α age z).1 ≤ (ageBand C H R α age z).2 ∧
    0 ≤ (ageBand C H R α age z).1 ∧
    (ageBand C H R α age z).2 ≤ z := by
  cases age with
  | inl u =>
    simp only [ageBand]
    exact ⟨le_rfl, le_rfl, hz.1⟩
  | inr a =>
    cases a with
    | inl j =>
      simp only [ageBand]
      exact ⟨by
        have h1 : 1 - z ≤ 1 := by linarith [hz.1]
        have h2 := mul_le_mul_of_nonneg_right h1 (pow_nonneg hz.1 (j.val + 1))
        simpa using h2,
        mul_nonneg (sub_nonneg.mpr hz.2) (pow_nonneg hz.1 _),
        by simpa using pow_le_pow_of_le_one hz.1 hz.2 (by omega : 1 ≤ j.val + 1)⟩
    | inr j =>
      by_cases hjR : j.val = R
      · simp only [ageBand, hjR, ite_true]
        exact ⟨pow_nonneg hz.1 _, le_rfl,
          by simpa using pow_le_pow_of_le_one hz.1 hz.2 (by omega : 1 ≤ H + 1)⟩
      · simp only [ageBand, hjR, ite_false]
        obtain ⟨hle, _⟩ := morris_band_gap C.U C.positive (morrisVal α j.val) (morrisVal_nonneg hα j.val)
        refine ⟨?_, mul_nonneg (sub_nonneg.mpr hz.2) (pow_nonneg hz.1 _),
          by simpa using pow_le_pow_of_le_one hz.1 hz.2 (by omega : 1 ≤ 2 * C.U + 1 + _ + 1)⟩
        have hpow := pow_le_pow_of_le_one hz.1 hz.2 (by omega :
          2 * C.U + 1 + Nat.floor (morrisVal α j.val / (1 + 1 / (4 * (C.U : ℝ)))) + 1 ≤
          2 * C.U + 1 + Nat.ceil (morrisVal α j.val / (1 - 1 / (4 * (C.U : ℝ)))) + 1)
        have h1 : 1 - z ≤ 1 := by linarith [hz.1]
        have hmul := mul_le_mul h1 hpow (pow_nonneg hz.1 _) zero_le_one
        simpa using hmul

theorem ageMaxTail_spec {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ)
    {α : ℝ} (hα : 0 < α) (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R)
    {z : ℝ} (hz : z ∈ Set.Icc (0 : ℝ) 1) :
    AgeAllowed C H R α s z (ageMaxTail C H R α s z) ∧
    ∀ x, AgeAllowed C H R α s z x → x ≤ ageMaxTail C H R α s z := by
  obtain ⟨mid, lo, hi⟩ := ageBand_bounds C H R hα s.2.2 hz
  cases b : s.2.1 <;>
    simp only [ageMaxTail, AgeAllowed, b, Bool.not_false, Bool.not_true, ite_true,
      Bool.false_eq_true, ite_false, RCFull.mass, Set.mem_Icc] <;>
    constructor <;>
    first
    | (intro x hx; obtain ⟨_, _, hx1, hx2⟩ := hx; linarith)
    | (refine ⟨⟨?_, ?_⟩, ?_, ?_, ?_⟩ <;> linarith [hz.2])

private theorem age_ordered_mass {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (hl : 0 < l)
    (hh : h < 1) {H R : ℕ} {α δ : ℝ} (cut : C.r ^ H ≤ δ) (hα : 0 < α)
    {age : MorrisAge C.U R} {b sym : Bool} {a z x y : ℝ}
    (ha : a ∈ Set.Icc l C.r) (hz : z ∈ Set.Icc C.s h)
    (hx : x ∈ Set.Icc (0 : ℝ) 1) (hy : y ∈ Set.Icc (0 : ℝ) 1)
    (latest : 1 - z ≤ RCFull.mass b y)
    (high : RCFull.mass (!b) x ≤ (ageBand C H R α age a).2)
    (low : (ageBand C H R α age z).1 ≤ RCFull.mass (!b) y) :
    a ^ (C.B + 1) * RCFull.mass sym x - z ^ (C.B + 1) * RCFull.mass sym y ≤ δ := by
  let B := C.B + 1
  have ap := hl.le.trans ha.1
  have rp := hl.trans C.lr
  have sp := rp.trans C.rs
  have zp := sp.le.trans hz.1
  have r1 := C.rs.trans (C.sh.trans hh)
  have s1 := C.sh.trans hh
  have d0 := (pow_nonneg rp.le H).trans cut
  have zpos := pow_nonneg zp B
  have apos := pow_nonneg ap B
  change a ^ B * _ - z ^ B * _ ≤ δ
  by_cases eq : sym = b
  · subst sym
    have lhs := mul_le_mul (pow_le_pow_left₀ ap ha.2 B) (RCFull.mass_unit hx b).2
      (RCFull.mass_unit hx b).1 (pow_nonneg rp.le B)
    have rhs := mul_le_mul (pow_le_pow_left₀ sp.le hz.1 B)
      ((sub_le_sub_left hz.2 1).trans latest) (sub_nonneg.mpr hh.le) zpos
    have payment := C.payment 0
    simp only [Nat.zero_div, Nat.add_zero, Nat.zero_add] at payment
    have cheap := pow_le_pow_of_le_one sp.le s1.le (show B ≤ B + 2 by omega)
    have bound : C.r ^ B ≤ (1 - h) * C.s ^ B :=
      payment.trans (mul_le_mul_of_nonneg_left cheap (sub_nonneg.mpr hh.le))
    linarith
  · have flip : sym = (!b) := (show ∀ f g : Bool, f ≠ g → f = (!g) by decide) _ _ eq
    subst sym
    cases age with
    | inl u =>
      change RCFull.mass (!b) x ≤ 0 at high
      have h0 : RCFull.mass (!b) x = 0 := le_antisymm high (RCFull.mass_unit hx (!b)).1
      rw [h0, mul_zero]
      linarith [mul_nonneg zpos (RCFull.mass_unit hy (!b)).1]
    | inr q =>
      cases q with
      | inl j =>
        change RCFull.mass (!b) x ≤ a ^ (j.val + 1) at high
        change (1 - z) * z ^ (j.val + 1) ≤ RCFull.mass (!b) y at low
        have small := (pow_le_pow_left₀ ap ha.2 (B + (j.val + 1))).trans
          (pow_le_pow_of_le_one rp.le r1.le (show B + j.val ≤ B + (j.val + 1) by omega))
        have cheap := pow_le_pow_of_le_one sp.le s1.le
          (show B + (j.val + 1) ≤ B + (j.val + j.val / C.U + 2) by
            have := Nat.zero_le (j.val / C.U); omega)
        have big := (pow_le_pow_left₀ sp.le hz.1 (B + (j.val + 1)))
        have lower := mul_le_mul_of_nonneg_left low zpos
        have lower' : (1 - h) * z ^ (B + (j.val + 1)) ≤ z ^ B * RCFull.mass (!b) y := by
          rw [pow_add]
          nlinarith [mul_le_mul_of_nonneg_right (sub_le_sub_left hz.2 1)
            (mul_nonneg zpos (pow_nonneg zp (j.val + 1)))]
        have upper := mul_le_mul_of_nonneg_left high apos
        rw [← pow_add] at upper
        have pay := (C.payment j.val).trans (mul_le_mul_of_nonneg_left cheap (sub_nonneg.mpr hh.le))
        have chain := upper.trans (small.trans (pay.trans
          ((mul_le_mul_of_nonneg_left big (sub_nonneg.mpr hh.le)).trans lower')))
        linarith
      | inr j =>
        by_cases hjR : j.val = R
        · simp only [ageBand, hjR, ite_true] at high
          have ub := mul_le_mul_of_nonneg_left high apos
          rw [← pow_add] at ub
          have val := (pow_le_pow_left₀ ap ha.2 (B + (H + 1))).trans
            (pow_le_pow_of_le_one rp.le r1.le (show H ≤ B + (H + 1) by omega))
          linarith [mul_nonneg zpos (RCFull.mass_unit hy (!b)).1]
        · simp only [ageBand, hjR, ite_false] at high low
          obtain ⟨_, hpHi⟩ := morris_band_gap C.U C.positive (morrisVal α j.val) (morrisVal_nonneg hα j.val)
          set p := 2 * C.U + 1 + Nat.floor (morrisVal α j.val / (1 + 1 / (4 * (C.U : ℝ))))
          set qhi := 2 * C.U + 1 + Nat.ceil (morrisVal α j.val / (1 - 1 / (4 * (C.U : ℝ))))
          change RCFull.mass (!b) x ≤ a ^ (p + 1) at high
          change (1 - z) * z ^ (qhi + 1) ≤ RCFull.mass (!b) y at low
          have small := (pow_le_pow_left₀ ap ha.2 (B + (p + 1))).trans
            (pow_le_pow_of_le_one rp.le r1.le (show B + p ≤ B + (p + 1) by omega))
          have cheap := pow_le_pow_of_le_one sp.le s1.le
            (show B + (qhi + 1) ≤ B + (p + p / C.U + 2) by omega)
          have big := pow_le_pow_left₀ sp.le hz.1 (B + (qhi + 1))
          have lower := mul_le_mul_of_nonneg_left low zpos
          have lower' : (1 - h) * z ^ (B + (qhi + 1)) ≤ z ^ B * RCFull.mass (!b) y := by
            rw [pow_add]
            nlinarith [mul_le_mul_of_nonneg_right (sub_le_sub_left hz.2 1)
              (mul_nonneg zpos (pow_nonneg zp (qhi + 1)))]
          have upper := mul_le_mul_of_nonneg_left high apos
          rw [← pow_add] at upper
          have pay := (C.payment p).trans (mul_le_mul_of_nonneg_left cheap (sub_nonneg.mpr hh.le))
          have chain := upper.trans (small.trans (pay.trans
            ((mul_le_mul_of_nonneg_left big (sub_nonneg.mpr hh.le)).trans lower')))
          linarith

private theorem age_ordered_voltage {l h δ : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ}
    (pk : RCFull.Peak l h k) (C : RCFull.Calibration l h k) {H R : ℕ} {α : ℝ}
    (cut : C.r ^ H ≤ δ) (hα : 0 < α)
    (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) (sym : Bool)
    {a z x y : ℝ} (ha : a ∈ Set.Icc l h) (hz : z ∈ Set.Icc l h) (az : a ≤ z)
    (va : AgeAllowed C H R α s a x) (wz : AgeAllowed C H R α s z y) :
    RCFull.mass sym (RCFull.rcEval a (RCFull.buffer s.1) + a ^ (C.B + 1) * x) -
    RCFull.mass sym (RCFull.rcEval z (RCFull.buffer s.1) + z ^ (C.B + 1) * y) ≤ h ^ k - l ^ k + δ := by
  obtain ⟨hx, _, ox⟩ := va
  obtain ⟨hy, ly, oy⟩ := wz
  let f := RCFull.buffer s.1
  let g := f.map (fun u => decide (u = sym))
  have len : f.length = C.B + 1 := by simp [f, RCFull.buffer]
  have mx := RCFull.mass_rcEval sym a f x
  have my := RCFull.mass_rcEval sym z f y
  rw [len] at mx my
  change RCFull.mass sym (RCFull.rcEval a f + _) - RCFull.mass sym (RCFull.rcEval z f + _) ≤ _
  rw [mx, my]
  change RCFull.rcEval a g + a ^ (C.B + 1) * RCFull.mass sym x -
    (RCFull.rcEval z g + z ^ (C.B + 1) * RCFull.mass sym y) ≤ _
  have ap := hl.trans_le ha.1
  have zp := hl.trans_le hz.1
  have d0 := (pow_nonneg (hl.trans C.lr).le H).trans cut
  by_cases far : C.r ≤ a ∨ z ≤ C.s
  · have pair := (abs_le.mp (RC.pair_bound ap le_rfl az le_rfl (hz.2.trans_lt hh)
      (C.interior a z ha.1 az hz.2 far) g.length (RCFull.recentFirst g))).1
    rw [← RCFull.rcEval_voltage, ← RCFull.rcEval_voltage] at pair
    have u := mul_le_mul (pow_le_pow_left₀ ap.le ha.2 (C.B + 1)) (RCFull.mass_unit hx sym).2
      (RCFull.mass_unit hx sym).1 (pow_nonneg (ap.le.trans ha.2) _)
    linarith [mul_nonneg (pow_nonneg zp.le (C.B + 1)) (RCFull.mass_unit hy sym).1]
  · push Not at far
    have pair := (abs_le.mp (RC.pair_bound hl ha.1 az hz.2 hh pk.2 g.length
      (RCFull.recentFirst g))).1
    rw [← RCFull.rcEval_voltage, ← RCFull.rcEval_voltage] at pair
    have m := age_ordered_mass C hl hh cut hα (sym := sym)
      ⟨ha.1, far.1.le⟩ ⟨far.2.le, hz.2⟩ hx hy ly ox.2 oy.1
    linarith

theorem age_envelope_width {l h δ : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ}
    (pk : RCFull.Peak l h k) (C : RCFull.Calibration l h k) {H R : ℕ} {α : ℝ}
    (cut : C.r ^ H ≤ δ) (hα : 0 < α)
    (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R)
    {a z x y : ℝ} (ha : a ∈ Set.Icc l h) (hz : z ∈ Set.Icc l h)
    (ax : AgeAllowed C H R α s a x) (zy : AgeAllowed C H R α s z y) :
    (RCFull.rcEval a (RCFull.buffer s.1) + a ^ (C.B + 1) * x) -
    (RCFull.rcEval z (RCFull.buffer s.1) + z ^ (C.B + 1) * y) ≤ h ^ k - l ^ k + δ := by
  rcases le_total a z with az | za
  · exact age_ordered_voltage hl hh pk C cut hα s true ha hz az ax zy
  · have back := age_ordered_voltage hl hh pk C cut hα s false hz ha za zy ax
    simp only [RCFull.mass, Bool.false_eq_true, ite_false] at back
    linarith

def ageUpperCurve {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ) (α : ℝ)
    (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) (z : ℝ) : ℝ :=
  RCFull.rcEval z (RCFull.buffer s.1) + z ^ (C.B + 1) * ageMaxTail C H R α s z

def ageStep (U R : ℕ) (α : ℝ) (same : Bool) (a a' : MorrisAge U R) : ℝ :=
  if same then
    match a with
    | Sum.inl () => if a' = Sum.inl () then 1 else 0
    | Sum.inr (Sum.inl j) =>
      if h : j.val < 2 * U then
        if a' = Sum.inr (Sum.inl ⟨j.val + 1, by omega⟩) then 1 else 0
      else
        if a' = Sum.inr (Sum.inr ⟨0, Nat.succ_pos R⟩) then 1 else 0
    | Sum.inr (Sum.inr j) =>
      match a' with
      | Sum.inr (Sum.inr j') => morrisMarkStep α R j j'
      | _ => 0
  else
    if a' = Sum.inr (Sum.inl ⟨0, Nat.succ_pos _⟩) then 1 else 0

private theorem ageStep_nonneg {U R : ℕ} {α : ℝ} (hα : 0 < α)
    (same : Bool) (a a' : MorrisAge U R) : 0 ≤ ageStep U R α same a a' := by
  unfold ageStep
  cases hsame : same
  · simp only [Bool.false_eq_true, ite_false]; split <;> norm_num
  · simp only [ite_true]
    cases a with
    | inl _ => dsimp only; split <;> norm_num
    | inr x =>
      cases x with
      | inl j =>
        dsimp only
        by_cases hlt : j.val < 2 * U
        · simp only [hlt, dite_true]; split <;> norm_num
        · simp only [hlt, dite_false]; split <;> norm_num
      | inr j =>
        cases a' with
        | inl _ => norm_num
        | inr y =>
          cases y with
          | inl _ => norm_num
          | inr j' => exact morrisMarkStep_nonneg hα R j j'

private theorem ageStep_sum (U R : ℕ) (α : ℝ) (same : Bool) (a : MorrisAge U R) :
    ∑ a' : MorrisAge U R, ageStep U R α same a a' = 1 := by
  unfold ageStep
  by_cases hsame : same = true
  · simp only [hsame, ite_true]
    rcases a with _ | (j | j)
    · simp
    · by_cases hlt : j.val < 2 * U
      · simp [hlt]
      · simp [hlt]
    · simp only [Fintype.sum_sum_type, Finset.univ_unique, Finset.sum_const_zero, zero_add]
      exact morrisMarkStep_sum α R j
  · simp [hsame]

def ageDist (α : ℝ) (U R : ℕ) (q : Option ℕ) (a : MorrisAge U R) : ℝ :=
  match q, a with
  | none, Sum.inl () => 1
  | some d, Sum.inr (Sum.inl j) => if j.val = d then 1 else 0
  | some d, Sum.inr (Sum.inr j) =>
    if 2 * U + 1 ≤ d then morrisCapped α R (d - (2 * U + 1)) j else 0
  | _, _ => 0

private theorem ageDist_nonneg {α : ℝ} (hα : 0 < α) (U R : ℕ) (q : Option ℕ)
    (a : MorrisAge U R) : 0 ≤ ageDist α U R q a := by
  cases q with
  | none =>
    cases a with
    | inl _ => simp [ageDist]
    | inr x => rcases x with _ | _ <;> simp [ageDist]
  | some d =>
    cases a with
    | inl _ => simp [ageDist]
    | inr x =>
      rcases x with j | j
      · simp only [ageDist]; split <;> norm_num
      · simp only [ageDist]
        split
        · induction (d - (2 * U + 1)) generalizing j with
          | zero => unfold morrisCapped; split <;> norm_num
          | succ m ih =>
            exact Finset.sum_nonneg fun k _ =>
              mul_nonneg (ih k) (morrisMarkStep_nonneg hα R k j)
        · exact le_rfl

private theorem ageDist_sum (α : ℝ) (U R : ℕ) (q : Option ℕ) :
    ∑ a : MorrisAge U R, ageDist α U R q a = 1 := by
  cases q with
  | none =>
    simp [ageDist, Fintype.sum_sum_type]
  | some d =>
    simp only [Fintype.sum_sum_type, ageDist, Finset.univ_unique, Finset.sum_singleton, zero_add]
    by_cases hd : d < 2 * U + 1
    · have h1 : (∑ x : Fin (2 * U + 1), if x.val = d then (1 : ℝ) else 0) = 1 := by
        let xd : Fin (2 * U + 1) := ⟨d, hd⟩
        have hif : ∀ x : Fin (2 * U + 1),
            (if x.val = d then (1 : ℝ) else 0) = if x = xd then 1 else 0 := by
          intro x
          by_cases hx : x = xd
          · subst hx; simp [xd]
          · have hv : x.val ≠ d := fun h => hx (Fin.ext h)
            simp [hx, hv]
        simp_rw [hif, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      have h2 : ¬ (2 * U + 1 ≤ d) := by omega
      simp [h1, h2]
    · have h1 : (∑ x : Fin (2 * U + 1), if x.val = d then (1 : ℝ) else 0) = 0 := by
        refine Finset.sum_eq_zero fun x _ => ?_
        have hne : x.val ≠ d := by omega
        simp [hne]
      have h2 : 2 * U + 1 ≤ d := by omega
      simp only [h1, zero_add, h2, ite_true]
      induction (d - (2 * U + 1)) with
      | zero =>
        let z0 : Fin (R + 1) := ⟨0, Nat.succ_pos R⟩
        have h0 : ∀ x : Fin (R + 1), morrisCapped α R 0 x = if x = z0 then 1 else 0 := by
          intro x
          unfold morrisCapped
          by_cases hx : x = z0
          · subst hx; simp [z0]
          · have hv : x.val ≠ 0 := fun h => hx (Fin.ext h)
            simp [hx, hv]
        simp_rw [h0, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      | succ m ih =>
        unfold morrisCapped
        rw [Finset.sum_comm]
        calc
          ∑ k : Fin (R + 1), ∑ k' : Fin (R + 1), morrisCapped α R m k * morrisMarkStep α R k k'
              = ∑ k : Fin (R + 1), morrisCapped α R m k * ∑ k' : Fin (R + 1), morrisMarkStep α R k k' := by
                refine Finset.sum_congr rfl fun k _ => by rw [← Finset.mul_sum]
          _ = ∑ k : Fin (R + 1), morrisCapped α R m k * 1 := by
                refine Finset.sum_congr rfl fun k _ => by rw [morrisMarkStep_sum]
          _ = 1 := by simpa using ih

def rcMorrisMachine {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ) (α : ℝ)
    (hα : 0 < α) (δ : ℝ) :
    RandAutonomous ((Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) Bool ℝ where
  init s := if s.1 = (fun _ => false) ∧ s.2.1 = false ∧ s.2.2 = Sum.inl () then 1 else 0
  init_nonneg s := by split <;> norm_num
  init_sum := by
    let s0 : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R := (fun _ => false, false, Sum.inl ())
    have heq : ∀ s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R,
        (if s.1 = (fun _ => false) ∧ s.2.1 = false ∧ s.2.2 = Sum.inl () then (1 : ℝ) else 0) =
        if s = s0 then 1 else 0 := by
      intro s
      by_cases hs : s = s0
      · subst hs; simp [s0]
      · have hnot : ¬ (s.1 = (fun _ => false) ∧ s.2.1 = false ∧ s.2.2 = Sum.inl ()) := by
          rintro ⟨h1, h2, h3⟩
          exact hs (Prod.ext h1 (Prod.ext h2 h3))
        simp [hs, hnot]
    simp_rw [heq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  step _ s u s' :=
    if s'.1 = RCFull.push u s.1 ∧ s'.2.1 = s.1 (Fin.last C.B) then
      ageStep C.U R α (s.1 (Fin.last C.B) == s.2.1) s.2.2 s'.2.2
    else 0
  step_nonneg _ s u s' := by
    split
    · exact ageStep_nonneg hα _ _ _
    · exact le_rfl
  step_sum _ s u := by
    rw [Fintype.sum_prod_type]
    have hsplit : ∀ b : Fin (C.B + 1) → Bool,
        (∑ x : Bool × MorrisAge C.U R,
          if b = RCFull.push u s.1 ∧ x.1 = s.1 (Fin.last C.B) then
            ageStep C.U R α (s.1 (Fin.last C.B) == s.2.1) s.2.2 x.2
          else 0) =
        if b = RCFull.push u s.1 then 1 else 0 := by
      intro b
      by_cases hb : b = RCFull.push u s.1
      · subst hb
        rw [Fintype.sum_prod_type]
        simp only [true_and]
        rw [Fintype.sum_bool]
        cases hs1 : s.1 (Fin.last C.B)
        · simp only [Bool.true_eq_false, ite_false, Finset.sum_const_zero, zero_add]
          exact ageStep_sum C.U R α _ s.2.2
        · simp only [Bool.false_eq_true, ite_false, Finset.sum_const_zero, add_zero]
          exact ageStep_sum C.U R α _ s.2.2
      · simp [hb]
    simp [hsplit]
  read _ s := sSup (ageUpperCurve C H R α s '' Set.Icc l h) - ((h ^ k - l ^ k) / 2 + δ)

private theorem runDist_morris {l h : ℝ} {k : ℕ} (C : RCFull.Calibration l h k) (H R : ℕ)
    {α : ℝ} (hα : 0 < α) (δ : ℝ) (w : List Bool)
    (s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) :
    runDist (rcMorrisMachine C H R α hα δ) (fun _ => ()) 0 (rcMorrisMachine C H R α hα δ).init w s =
      if s.1 = (detAgeRun C.B w).1 ∧ s.2.1 = (detAgeRun C.B w).2.1 then
        ageDist α C.U R (detAgeRun C.B w).2.2 s.2.2
      else 0 := by
  induction w using List.reverseRecOn generalizing s with
  | nil =>
    simp only [runDist, detAgeRun, List.foldl_nil, rcMorrisMachine]
    by_cases h12 : s.1 = (fun _ => false) ∧ s.2.1 = false
    · simp only [h12, true_and, ite_true]
      rcases s.2.2 with _ | (j | j)
      · simp [ageDist]
      · simp [ageDist]
      · simp [ageDist]
    · simp only [h12, ite_false]
      by_cases h1 : s.1 = (fun _ => false)
      · have h2 : s.2.1 ≠ false := fun h => h12 ⟨h1, h⟩
        simp [h2]
      · simp [h1]
  | append_singleton w u ih =>
    rw [runDist_append, runDist, runDist, advanceDist, detAgeRun_snoc]
    set cur := detAgeRun C.B w
    set b := cur.1 (Fin.last C.B)
    have hprev : ∀ s0 : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R,
        runDist (rcMorrisMachine C H R α hα δ) (fun _ => ()) 0 (rcMorrisMachine C H R α hα δ).init w s0 =
        if s0.1 = cur.1 ∧ s0.2.1 = cur.2.1 then ageDist α C.U R cur.2.2 s0.2.2 else 0 := ih
    simp_rw [hprev]
    rw [Fintype.sum_prod_type]
    have hsum1 : ∀ buf0 : Fin (C.B + 1) → Bool,
        (∑ p : Bool × MorrisAge C.U R,
          (if buf0 = cur.1 ∧ p.1 = cur.2.1 then ageDist α C.U R cur.2.2 p.2 else 0) *
            (rcMorrisMachine C H R α hα δ).step () (buf0, p.1, p.2) u s) =
        if buf0 = cur.1 then
          if s.1 = RCFull.push u cur.1 ∧ s.2.1 = b then
            ∑ a0 : MorrisAge C.U R,
              ageDist α C.U R cur.2.2 a0 * ageStep C.U R α (b == cur.2.1) a0 s.2.2
          else 0
        else 0 := by
      intro buf0
      by_cases hbuf : buf0 = cur.1
      · subst hbuf
        rw [Fintype.sum_prod_type, Fintype.sum_bool]
        cases hc2 : cur.2.1
        · simp [rcMorrisMachine, b]
        · simp [rcMorrisMachine, b]
      · simp [hbuf]
    simp_rw [hsum1, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    change (if s.1 = RCFull.push u cur.1 ∧ s.2.1 = cur.1 (Fin.last C.B) then
        ∑ a0 : MorrisAge C.U R,
          ageDist α C.U R cur.2.2 a0 * ageStep C.U R α (cur.1 (Fin.last C.B) == cur.2.1) a0 s.2.2
      else 0) =
      if s.1 = RCFull.push u cur.1 ∧ s.2.1 = cur.1 (Fin.last C.B) then
        ageDist α C.U R
          (if cur.1 (Fin.last C.B) = cur.2.1 then Option.map Nat.succ cur.2.2 else some 0) s.2.2
      else 0
    by_cases hs : s.1 = RCFull.push u cur.1 ∧ s.2.1 = cur.1 (Fin.last C.B)
    · simp only [hs]
      by_cases hbm : cur.1 (Fin.last C.B) = cur.2.1
      · simp only [hbm, beq_self_eq_true, ite_true]
        cases hq : cur.2.2 with
        | none =>
          simp only [Option.map_none]
          have hsum_none : (∑ a0 : MorrisAge C.U R, ageDist α C.U R none a0 * ageStep C.U R α true a0 s.2.2) =
              ageStep C.U R α true (Sum.inl ()) s.2.2 := by
            rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
            simp [ageDist]
          rw [hsum_none]
          rcases s.2.2 with _ | (j | j)
          · simp [ageStep, ageDist]
          · simp [ageStep, ageDist]
          · simp [ageStep, ageDist]
        | some d =>
          simp only [Option.map_some]
          by_cases hd : d < 2 * C.U
          · have hlt : d < 2 * C.U + 1 := by omega
            have hlt1 : d + 1 < 2 * C.U + 1 := by omega
            let jd : Fin (2 * C.U + 1) := ⟨d, hlt⟩
            let jd1 : Fin (2 * C.U + 1) := ⟨d + 1, hlt1⟩
            have hsum_age :
                (∑ a0 : MorrisAge C.U R, ageDist α C.U R (some d) a0 * ageStep C.U R α true a0 s.2.2) =
                ageStep C.U R α true (Sum.inr (Sum.inl jd)) s.2.2 := by
              rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
              simp only [Finset.univ_unique, Finset.sum_singleton, ageDist, zero_mul, zero_add]
              have hr0 : (∑ x : Fin (R + 1), (if 2 * C.U + 1 ≤ d then morrisCapped α R (d - (2 * C.U + 1)) x else 0) *
                  ageStep C.U R α true (Sum.inr (Sum.inr x)) s.2.2) = 0 := by
                refine Finset.sum_eq_zero fun x _ => ?_
                have : ¬ 2 * C.U + 1 ≤ d := by omega
                simp [this]
              rw [hr0, add_zero]
              have hfin : ∀ x : Fin (2 * C.U + 1),
                  (if x.val = d then (1 : ℝ) else 0) * ageStep C.U R α true (Sum.inr (Sum.inl x)) s.2.2 =
                  if x = jd then ageStep C.U R α true (Sum.inr (Sum.inl jd)) s.2.2 else 0 := by
                intro x
                by_cases hx : x = jd
                · subst hx; simp [jd]
                · have hv : x.val ≠ d := fun h => hx (Fin.ext h)
                  simp [hx, hv]
              simp_rw [hfin, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
            rw [hsum_age]
            dsimp only [ageStep]
            simp only [ite_true, show jd.val < 2 * C.U from hd, dite_true]
            rcases s.2.2 with _ | (j' | j')
            · simp [ageDist]
            · by_cases hj' : j'.val = d + 1
              · have heq1 : (Sum.inr (Sum.inl j') : MorrisAge C.U R) = Sum.inr (Sum.inl jd1) := by
                  congr 1; congr 1; apply Fin.ext; exact hj'
                have hjd : (⟨jd.val + 1, hlt1⟩ : Fin (2 * C.U + 1)) = jd1 := rfl
                simp [ageDist, hj', heq1, hjd]
              · have hne : (Sum.inr (Sum.inl j') : MorrisAge C.U R) ≠ Sum.inr (Sum.inl jd1) := by
                  intro h
                  injection h with h1
                  injection h1 with h2
                  exact hj' (congrArg Fin.val h2)
                have hjd : (⟨jd.val + 1, hlt1⟩ : Fin (2 * C.U + 1)) = jd1 := rfl
                simp only [hjd, ageDist, hj', hne, ite_false]
            · have hnd : ¬ 2 * C.U + 1 ≤ d + 1 := by omega
              simp [ageDist, hnd]
          · by_cases hdEq : d = 2 * C.U
            · subst hdEq
              let jd : Fin (2 * C.U + 1) := ⟨2 * C.U, by omega⟩
              have hsum_age :
                  (∑ a0 : MorrisAge C.U R, ageDist α C.U R (some (2 * C.U)) a0 * ageStep C.U R α true a0 s.2.2) =
                  ageStep C.U R α true (Sum.inr (Sum.inl jd)) s.2.2 := by
                rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
                simp only [Finset.univ_unique, Finset.sum_singleton, ageDist, zero_mul, zero_add]
                have hr0 : (∑ x : Fin (R + 1), (if 2 * C.U + 1 ≤ 2 * C.U then
                    morrisCapped α R (2 * C.U - (2 * C.U + 1)) x else 0) *
                    ageStep C.U R α true (Sum.inr (Sum.inr x)) s.2.2) = 0 := by
                  refine Finset.sum_eq_zero fun x _ => ?_
                  simp [show ¬ 2 * C.U + 1 ≤ 2 * C.U by omega]
                rw [hr0, add_zero]
                have hfin : ∀ x : Fin (2 * C.U + 1),
                    (if x.val = 2 * C.U then (1 : ℝ) else 0) * ageStep C.U R α true (Sum.inr (Sum.inl x)) s.2.2 =
                    if x = jd then ageStep C.U R α true (Sum.inr (Sum.inl jd)) s.2.2 else 0 := by
                  intro x
                  by_cases hx : x = jd
                  · subst hx; simp [jd]
                  · have hv : x.val ≠ 2 * C.U := fun h => hx (Fin.ext h)
                    simp [hx, hv]
                simp_rw [hfin, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
              rw [hsum_age]
              dsimp only [ageStep]
              simp only [ite_true, show ¬ jd.val < 2 * C.U by simp [jd], dite_false]
              rcases s.2.2 with _ | (j' | j')
              · simp [ageDist]
              · simp [ageDist, show j'.val ≠ 2 * C.U + 1 by omega]
              · simp only [ageDist, ite_true, le_refl, Nat.sub_self]
                unfold morrisCapped
                by_cases hj0 : j'.val = 0
                · have heq : (Sum.inr (Sum.inr j') : MorrisAge C.U R) = Sum.inr (Sum.inr ⟨0, Nat.succ_pos R⟩) := by
                    congr 1; congr 1; apply Fin.ext; exact hj0
                  simp [hj0, heq]
                · have hne : (Sum.inr (Sum.inr j') : MorrisAge C.U R) ≠ Sum.inr (Sum.inr ⟨0, Nat.succ_pos R⟩) := by
                    intro h; injection h with h1; injection h1 with h2; exact hj0 (congrArg Fin.val h2)
                  simp only [hj0, hne, ite_false]
            · have hge : 2 * C.U + 1 ≤ d := by omega
              have hge' : 2 * C.U + 1 ≤ d + 1 := by omega
              have hdiff : (d + 1) - (2 * C.U + 1) = (d - (2 * C.U + 1)) + 1 := by omega
              rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
              simp only [Finset.univ_unique, Finset.sum_singleton, ageDist, zero_mul, zero_add]
              have hl0 : (∑ x : Fin (2 * C.U + 1),
                  (if x.val = d then (1 : ℝ) else 0) * ageStep C.U R α true (Sum.inr (Sum.inl x)) s.2.2) = 0 := by
                refine Finset.sum_eq_zero fun x _ => ?_
                simp [show x.val ≠ d by omega]
              rw [hl0, zero_add]
              rcases s.2.2 with _ | (j' | j')
              · simp [ageStep]
              · simp [ageStep, show j'.val ≠ d + 1 by omega]
              · simp only [hge, hge', hdiff, ite_true, ageStep]
                rfl
      · simp only [beq_iff_eq, hbm, ite_false, ageStep]
        have hsum : (∑ a0 : MorrisAge C.U R, ageDist α C.U R cur.2.2 a0 *
            if s.2.2 = Sum.inr (Sum.inl ⟨0, Nat.succ_pos (2 * C.U)⟩) then (1 : ℝ) else 0) =
            if s.2.2 = Sum.inr (Sum.inl ⟨0, Nat.succ_pos (2 * C.U)⟩) then 1 else 0 := by
          rw [← Finset.sum_mul, ageDist_sum, one_mul]
        rw [hsum]
        rcases s.2.2 with _ | (j' | j')
        · simp [ageDist]
        · by_cases hj0 : j'.val = 0
          · have heq : (Sum.inr (Sum.inl j') : MorrisAge C.U R) = Sum.inr (Sum.inl ⟨0, Nat.succ_pos (2 * C.U)⟩) := by
              congr 1; congr 1; apply Fin.ext; exact hj0
            simp [ageDist, heq, hj0]
          · have hne : (Sum.inr (Sum.inl j') : MorrisAge C.U R) ≠ Sum.inr (Sum.inl ⟨0, Nat.succ_pos (2 * C.U)⟩) := by
              intro h; injection h with h1; injection h1 with h2; exact hj0 (congrArg Fin.val h2)
            simp only [ageDist, hne, hj0, ite_false]
        · simp [ageDist]
    · simp only [hs, ite_false]

def RCWindowOK (l h tol : ℝ) (w : List Bool) (y : ℝ) : Prop :=
  ∀ z ∈ Set.Icc l h, |RCFull.rcEval z w - y| ≤ tol

private theorem rcMorris_read_safe {l h δ : ℝ} (hl : 0 < l) (hh : h < 1) {k : ℕ}
    (pk : RCFull.Peak l h k) (C : RCFull.Calibration l h k) {H R : ℕ} {α : ℝ}
    (cut : C.r ^ H ≤ δ) (hα : 0 < α)
    (w : List Bool) {age : MorrisAge C.U R}
    (hg : ageGood H R α (detAgeRun C.B w).2.2 age) :
    RCWindowOK l h ((h ^ k - l ^ k) / 2 + δ) w
      ((rcMorrisMachine C H R α hα δ).read () ((detAgeRun C.B w).1, (detAgeRun C.B w).2.1, age)) := by
  let sDet := detAgeRun C.B w
  let s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R := (sDet.1, sDet.2.1, age)
  intro a ha
  let V := ageUpperCurve C H R α s '' Set.Icc l h
  have hz01 : a ∈ Set.Icc (0 : ℝ) 1 := ⟨hl.le.trans ha.1, ha.2.trans hh.le⟩
  obtain ⟨x, hx, heval, hlat, hold⟩ := representsExact C.B w hz01
  change RCFull.rcEval a w = RCFull.rcEval a (RCFull.buffer sDet.1) + a ^ (C.B + 1) * x at heval
  have hcov : RCFull.mass (!sDet.2.1) x ∈ Set.Icc (ageBand C H R α age a).1 (ageBand C H R α age a).2 :=
    ageBand_covers C hα hg hz01 hold
  have ax : AgeAllowed C H R α s a x := ⟨hx, hlat, hcov⟩
  have mem : ageUpperCurve C H R α s a ∈ V := ⟨a, ha, rfl⟩
  have ub : ∀ y ∈ V, y ≤ RCFull.rcEval a w + (h ^ k - l ^ k + δ) := by
    rintro _ ⟨z, hz, rfl⟩
    have hz01' : z ∈ Set.Icc (0 : ℝ) 1 := ⟨hl.le.trans hz.1, hz.2.trans hh.le⟩
    have bound := age_envelope_width hl hh pk C cut hα s hz ha
      (ageMaxTail_spec C H R hα s hz01').1 ax
    dsimp only [ageUpperCurve] at *
    linarith
  have upper := csSup_le ⟨_, mem⟩ ub
  have lower : RCFull.rcEval a w ≤ sSup V := by
    apply le_trans _ (le_csSup ⟨_, ub⟩ mem)
    rw [heval]
    apply add_le_add le_rfl
    exact mul_le_mul_of_nonneg_left ((ageMaxTail_spec C H R hα s hz01).2 x ax)
      (pow_nonneg (hl.le.trans ha.1) _)
  have hread : (rcMorrisMachine C H R α hα δ).read () s = sSup V - ((h ^ k - l ^ k) / 2 + δ) := rfl
  change |RCFull.rcEval a w - (rcMorrisMachine C H R α hα δ).read () s| ≤ (h ^ k - l ^ k) / 2 + δ
  rw [hread]
  have hd0 : 0 ≤ δ := (pow_nonneg (hl.trans C.lr).le H).trans cut
  exact abs_le.mpr ⟨by linarith, by linarith⟩

private theorem ageDist_fail_bound {U H R : ℕ} (hU : 0 < U) (hR : 0 < R)
    {α η : ℝ} (hα : 0 < α) (_hαhalf : α ≤ 1 / 2)
    (hcap : 2 * (H : ℝ) ≤ morrisVal α R)
    (hη : α / (2 * (1 / (4 * (U : ℝ))) ^ 2) ≤ η)
    (q : Option ℕ) :
    ∑ a : MorrisAge U R, (if ageGood H R α q a then 0 else ageDist α U R q a) ≤ η := by
  have hηpos : 0 ≤ η := le_trans (by positivity) hη
  cases q with
  | none =>
    simp only [Fintype.sum_sum_type, Finset.univ_unique, Finset.sum_singleton, ageGood, ageDist]
    simpa using hηpos
  | some d =>
    by_cases hd : d < 2 * U + 1
    · have hzero : ∀ a : MorrisAge U R,
          (if ageGood H R α (some d) a then (0 : ℝ) else ageDist α U R (some d) a) = 0 := by
        intro a
        rcases a with _ | (j | j)
        · simp [ageDist]
        · by_cases hjd : j.val = d
          · simp [ageGood, hjd]
          · simp [ageDist, hjd]
        · have : ¬ 2 * U + 1 ≤ d := by omega
          simp [ageDist, this]
      simp [hzero, hηpos]
    · have hge : 2 * U + 1 ≤ d := by omega
      set m : ℕ := d - (2 * U + 1)
      set ε : ℝ := 1 / (4 * (U : ℝ))
      have hεpos : 0 < ε := by dsimp [ε]; positivity
      have hεle : ε ≤ 1 / 4 := by
        have h1 : (1 : ℝ) ≤ (U : ℝ) := by exact_mod_cast hU
        dsimp [ε]
        rw [div_le_div_iff₀ (by positivity) (by norm_num)]
        linarith
      rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
      have hleft : (if ageGood (U := U) H R α (some d) (Sum.inl ()) then (0 : ℝ)
          else ageDist α U R (some d) (Sum.inl ())) = 0 := by
        simp [ageDist]
      have hmid : (∑ j : Fin (2 * U + 1),
          if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inl j)) then (0 : ℝ)
          else ageDist α U R (some d) (Sum.inr (Sum.inl j))) = 0 := by
        refine Finset.sum_eq_zero fun j _ => ?_
        have hne : j.val ≠ d := by omega
        simp [ageDist, hne]
      simp only [Finset.univ_unique, Finset.sum_singleton, hleft, hmid, zero_add]
      have hright :
          (∑ j : Fin (R + 1),
            if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr j)) then (0 : ℝ)
            else ageDist α U R (some d) (Sum.inr (Sum.inr j))) ≤
          ∑ j ∈ Finset.range (m + 1),
            (if ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| then morrisUncapped α m j else 0) := by
        let kTop : Fin (R + 1) := ⟨R, Nat.lt_succ_self R⟩
        have hsplit := Finset.add_sum_erase Finset.univ
          (fun j : Fin (R + 1) =>
            if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr j)) then (0 : ℝ)
            else ageDist α U R (some d) (Sum.inr (Sum.inr j)))
          (Finset.mem_univ kTop)
        rw [← hsplit]
        have hlt_terms :
            ∑ j ∈ Finset.univ.erase kTop,
              (if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr j)) then (0 : ℝ)
               else ageDist α U R (some d) (Sum.inr (Sum.inr j))) =
            ∑ k ∈ Finset.range R,
              (if ε * (m : ℝ) < |morrisVal α k - (m : ℝ)| then morrisUncapped α m k else 0) := by
          have hinj : ∀ j : Fin (R + 1), j ∈ Finset.univ.erase kTop →
              (if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr j)) then (0 : ℝ)
               else ageDist α U R (some d) (Sum.inr (Sum.inr j))) =
              if ε * (m : ℝ) < |morrisVal α j.val - (m : ℝ)| then morrisUncapped α m j.val else 0 := by
            intro j hj
            have hne : j ≠ kTop := (Finset.mem_erase.mp hj).1
            have hval : j.val ≠ R := fun h => hne (Fin.ext h)
            have hlt : j.val < R := by omega
            have hcop := morrisCapped_coupling (α := α) R hR m j
            simp only [ageGood, ageDist, hge, ite_true, hval, ite_false, true_and, m, ε]
            rw [hcop]
            simp only [hlt, ite_true]
            split <;> split <;> first | rfl | exfalso; linarith
          rw [Finset.sum_congr rfl hinj]
          refine Finset.sum_bij (fun j _ => j.val) ?_ ?_ ?_ ?_
          · intro j hj
            have hne := (Finset.mem_erase.mp hj).1
            have : j.val ≠ R := fun h => hne (Fin.ext h)
            exact Finset.mem_range.mpr (by omega)
          · intro j1 _ j2 _ h; exact Fin.ext h
          · intro k hk
            have hkR : k < R := Finset.mem_range.mp hk
            refine ⟨⟨k, by omega⟩, Finset.mem_erase.mpr
              ⟨Fin.ne_of_val_ne (by dsimp [kTop]; omega), Finset.mem_univ _⟩, rfl⟩
          · intro _ _; rfl
        rw [hlt_terms]
        by_cases hRm : R ≤ m
        · have hRtop :
              (if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr kTop)) then (0 : ℝ)
               else ageDist α U R (some d) (Sum.inr (Sum.inr kTop))) ≤
              ∑ j ∈ Finset.Ico R (m + 1),
                (if ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| then morrisUncapped α m j else 0) := by
            by_cases hHd : H ≤ d
            · simp only [ageGood, hge, kTop, ite_true, hHd, true_and]
              exact Finset.sum_nonneg fun _ _ => by split <;> [exact morrisUncapped_nonneg hα _ _; exact le_rfl]
            · have hHd_lt : d < H := by omega
              simp only [ageGood, hge, kTop, ite_true, hHd, ite_false, and_false, ageDist]
              rw [morrisCapped_coupling (α := α) R hR m kTop]
              simp only [kTop, lt_self_iff_false, ite_false]
              have hrange : Finset.range (m + 1) = Finset.range R ∪ Finset.Ico R (m + 1) := by
                ext x; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
              rw [hrange, Finset.sum_union (Finset.disjoint_left.mpr fun x hx1 hx2 => by
                simp only [Finset.mem_range, Finset.mem_Ico] at hx1 hx2; omega)]
              have h0 : (∑ j ∈ Finset.range R, if R ≤ j then morrisUncapped α m j else 0) = 0 := by
                refine Finset.sum_eq_zero fun j hj => ?_
                simp [show ¬ R ≤ j by have := Finset.mem_range.mp hj; omega]
              rw [h0, zero_add]
              refine Finset.sum_le_sum fun j hj => ?_
              have hjR : R ≤ j := (Finset.mem_Ico.mp hj).1
              have hmono : morrisVal α R ≤ morrisVal α j := by
                unfold morrisVal
                exact div_le_div_of_nonneg_right
                  (sub_le_sub_right (pow_le_pow_right₀ (by linarith) hjR) 1) hα.le
              have hbad : ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| := by
                have hm_le : m ≤ d := by dsimp [m]; omega
                have hmH : (m : ℝ) < (H : ℝ) := by exact_mod_cast (lt_of_le_of_lt hm_le hHd_lt)
                have hm0 : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
                have hgt : (1 + ε) * (m : ℝ) < morrisVal α j := by nlinarith
                have hpos : 0 < morrisVal α j - (m : ℝ) := by nlinarith
                rw [abs_of_pos hpos]
                linarith
              simp [hjR, hbad]
          have hsub : (∑ j ∈ Finset.range R,
              if ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| then morrisUncapped α m j else 0) +
              (∑ j ∈ Finset.Ico R (m + 1),
              if ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| then morrisUncapped α m j else 0) =
              ∑ j ∈ Finset.range (m + 1),
                if ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| then morrisUncapped α m j else 0 := by
            have hrange : Finset.range (m + 1) = Finset.range R ∪ Finset.Ico R (m + 1) := by
              ext x; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
            rw [hrange, Finset.sum_union (Finset.disjoint_left.mpr fun x hx1 hx2 => by
              simp only [Finset.mem_range, Finset.mem_Ico] at hx1 hx2; omega)]
          linarith
        · have hmR : m + 1 ≤ R := by omega
          have hRzero :
              (if ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr kTop)) then (0 : ℝ)
               else ageDist α U R (some d) (Sum.inr (Sum.inr kTop))) = 0 := by
            by_cases hg : ageGood (U := U) H R α (some d) (Sum.inr (Sum.inr kTop))
            · simp [hg]
            · simp only [hg, ite_false, ageDist, hge, ite_true]
              rw [morrisCapped_coupling (α := α) R hR m kTop]
              simp only [kTop, lt_self_iff_false, ite_false]
              refine Finset.sum_eq_zero fun j hj => ?_
              have hjm := Finset.mem_range.mp hj
              simp [show ¬ R ≤ j by omega]
          rw [hRzero, zero_add]
          have hrange : Finset.range R = Finset.range (m + 1) ∪ Finset.Ico (m + 1) R := by
            ext x; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Ico]; omega
          rw [hrange, Finset.sum_union (Finset.disjoint_left.mpr fun x hx1 hx2 => by
            simp only [Finset.mem_range, Finset.mem_Ico] at hx1 hx2; omega)]
          have hdrop : (∑ j ∈ Finset.Ico (m + 1) R,
              if ε * (m : ℝ) < |morrisVal α j - (m : ℝ)| then morrisUncapped α m j else 0) = 0 := by
            refine Finset.sum_eq_zero fun j hj => ?_
            have hj1 := (Finset.mem_Ico.mp hj).1
            rw [morrisUncapped_support m j (by omega)]
            simp
          rw [hdrop, add_zero]
      exact hright.trans ((morris_chebyshev hα hεpos m).trans hη)

private theorem bernoulli_real {α : ℝ} (hα : 0 ≤ α) :
    ∀ n : ℕ, 1 + (n : ℝ) * α ≤ (1 + α) ^ n
  | 0 => by simp
  | n + 1 => by
    have ih := bernoulli_real hα n
    rw [pow_succ, Nat.cast_add, Nat.cast_one]
    have hmul : (1 + (n : ℝ) * α) * (1 + α) ≤ (1 + α) ^ n * (1 + α) :=
      mul_le_mul_of_nonneg_right ih (by linarith)
    have hsq : 0 ≤ (n : ℝ) * α * α := by positivity
    linarith

private theorem morrisVal_cap_pow {α : ℝ} (hα : 0 < α) (_hαhalf : α ≤ 1 / 2) (H : ℕ) :
    let q := Nat.ceil (1 / α)
    2 * (H : ℝ) ≤ morrisVal α (q * (H.log2 + 2)) := by
  intro q
  have hqp : 1 ≤ q := Nat.ceil_pos.mpr (one_div_pos.mpr hα)
  have hber : (2 : ℝ) ≤ (1 + α) ^ q := by
    have hb := bernoulli_real hα.le q
    have hqge : (1 : ℝ) / α ≤ (q : ℝ) := Nat.le_ceil _
    have hmul : 1 ≤ (q : ℝ) * α := by
      have := mul_le_mul_of_nonneg_right hqge hα.le
      rwa [one_div_mul_cancel hα.ne'] at this
    linarith
  have hlog : H + 1 ≤ 2 ^ (H.log2 + 1) := by
    have hlt := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) H
    rw [← Nat.log2_eq_log_two] at hlt
    exact hlt
  have hpow2 : 2 * (H : ℝ) + 2 ≤ ((2 : ℝ) ^ (H.log2 + 2)) := by
    have hpowN : 2 * (H + 1) ≤ 2 ^ (H.log2 + 2) := by
      rw [pow_succ']
      omega
    exact_mod_cast hpowN
  have hpow : 2 * (H : ℝ) + 2 ≤ (1 + α) ^ (q * (H.log2 + 2)) := by
    rw [pow_mul]
    calc
      2 * (H : ℝ) + 2 ≤ (2 : ℝ) ^ (H.log2 + 2) := hpow2
      _ ≤ ((1 + α) ^ q) ^ (H.log2 + 2) := pow_le_pow_left₀ (by norm_num) hber _
  have hrhs : 2 * α * (H : ℝ) + 1 ≤ 2 * (H : ℝ) + 2 := by
    have hH0 : (0 : ℝ) ≤ (H : ℝ) := Nat.cast_nonneg H
    have h2 : 2 * α ≤ 1 := by linarith
    have h1 : 2 * α * (H : ℝ) ≤ (H : ℝ) := by
      simpa [one_mul] using mul_le_mul_of_nonneg_right h2 hH0
    linarith [hH0]
  have hdiff : 2 * α * (H : ℝ) ≤ (1 + α) ^ (q * (H.log2 + 2)) - 1 := by linarith
  unfold morrisVal
  rw [le_div_iff₀ hα]
  nlinarith

private theorem geometric_cutoff_rc {r : ℝ} (rp : 0 < r) (rh : r < 1) :
    ∃ d : ℕ, ∀ δ > 0, r ^ (2 ^ d * RCFull.M δ) ≤ δ := by
  obtain ⟨d, cut⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one rp.le rh).eventually_lt_const (Real.exp_pos (-1)))
  have contraction := (Real.log_lt_log (pow_pos rp _) (cut (2 ^ d) Nat.lt_two_pow_self.le)).le
  rw [Real.log_pow, Real.log_exp] at contraction
  refine ⟨d, ?_⟩
  intro δ hd
  have lc : -Real.log δ ≤ (RCFull.M δ : ℝ) := (Nat.le_ceil _).trans
    (by exact_mod_cast (le_max_right 1 ⌈-Real.log δ⌉₊))
  apply (Real.log_le_log_iff (pow_pos rp _) hd).mp
  rw [Real.log_pow, Nat.cast_mul]
  nlinarith [mul_le_mul_of_nonneg_right contraction (Nat.cast_nonneg (RCFull.M δ))]

/-- Randomized clock-free autonomous RC predictor via Morris approximate age counting. -/
theorem rc_randomized_autonomous_upper {l h : ℝ} (hl : 0 < l) (lh : l < h) (hh : h < 1)
    {k : ℕ} (pk : RCFull.Peak l h k) :
    ∃ c : ℕ, ∀ {δ η : ℝ}, 0 < δ → 0 < η → η ≤ 1 →
      ∃ (S : Type) (_ : Fintype S) (A : RandAutonomous S Bool ℝ),
        RandSafe A (fun _ => ()) (RCWindowOK l h ((h ^ k - l ^ k) / 2 + δ)) η ∧
        Fintype.card S ≤ c * Nat.ceil (1 / η) * RCFull.L δ := by
  obtain ⟨C⟩ := RCFull.calibration_exists hl lh hh pk
  obtain ⟨d, hcut⟩ := geometric_cutoff_rc (hl.trans C.lr) (C.rs.trans (C.sh.trans hh))
  let K0 := 2 ^ (C.B + 1) * 2
  let cα := 8 * C.U ^ 2 + 2
  let c := K0 * (2 * C.U + 3 + (cα + 1) * (d + 2))
  refine ⟨c, ?_⟩
  intro δ η hδ hη _hη1
  let H := 2 ^ d * RCFull.M δ
  have cut : C.r ^ H ≤ δ := hcut δ hδ
  let ε : ℝ := 1 / (4 * (C.U : ℝ))
  let α : ℝ := min (1 / 2) (2 * η * ε ^ 2)
  have hU1 : (1 : ℝ) ≤ (C.U : ℝ) := by exact_mod_cast C.positive
  have hUpos : (0 : ℝ) < C.U := by linarith
  have hεpos : 0 < ε := by dsimp [ε]; positivity
  have hαpos : 0 < α := lt_min (by norm_num) (by positivity)
  have hαhalf : α ≤ 1 / 2 := min_le_left _ _
  have hη_bound : α / (2 * ε ^ 2) ≤ η := by
    have hle : α ≤ 2 * η * ε ^ 2 := min_le_right _ _
    rw [div_le_iff₀ (by positivity)]
    linarith
  let q := Nat.ceil (1 / α)
  let R := q * (H.log2 + 2)
  have hqp : 1 ≤ q := Nat.ceil_pos.mpr (one_div_pos.mpr hαpos)
  have hRpos : 0 < R := Nat.mul_pos hqp (by omega)
  have hcap : 2 * (H : ℝ) ≤ morrisVal α R := morrisVal_cap_pow hαpos hαhalf H
  let A := rcMorrisMachine C H R α hαpos δ
  refine ⟨_, inferInstance, A, ?_, ?_⟩
  · intro w
    unfold failProb
    have hrun : ∀ s : (Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R,
        runDist A (fun _ => ()) 0 A.init w s =
        if s.1 = (detAgeRun C.B w).1 ∧ s.2.1 = (detAgeRun C.B w).2.1 then
          ageDist α C.U R (detAgeRun C.B w).2.2 s.2.2
        else 0 := fun s => runDist_morris C H R hαpos δ w s
    simp_rw [hrun]
    rw [Fintype.sum_prod_type]
    have hbuf : ∀ b0 : Fin (C.B + 1) → Bool,
        (∑ p : Bool × MorrisAge C.U R,
          if RCWindowOK l h ((h ^ k - l ^ k) / 2 + δ) w (A.read () (b0, p)) then 0
          else if b0 = (detAgeRun C.B w).1 ∧ p.1 = (detAgeRun C.B w).2.1 then
            ageDist α C.U R (detAgeRun C.B w).2.2 p.2
          else 0) =
        if b0 = (detAgeRun C.B w).1 then
          ∑ age : MorrisAge C.U R,
            if RCWindowOK l h ((h ^ k - l ^ k) / 2 + δ) w (A.read () (b0, (detAgeRun C.B w).2.1, age)) then 0
            else ageDist α C.U R (detAgeRun C.B w).2.2 age
        else 0 := by
      intro b0
      by_cases hb0 : b0 = (detAgeRun C.B w).1
      · subst hb0
        rw [Fintype.sum_prod_type, Fintype.sum_bool]
        cases (detAgeRun C.B w).2.1 <;> simp
      · simp [hb0]
    simp_rw [hbuf, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    have hfail :
        (∑ age : MorrisAge C.U R,
          if RCWindowOK l h ((h ^ k - l ^ k) / 2 + δ) w
            (A.read () ((detAgeRun C.B w).1, (detAgeRun C.B w).2.1, age)) then 0
          else ageDist α C.U R (detAgeRun C.B w).2.2 age) ≤
        ∑ age : MorrisAge C.U R,
          if ageGood (U := C.U) H R α (detAgeRun C.B w).2.2 age then 0
          else ageDist α C.U R (detAgeRun C.B w).2.2 age := by
      refine Finset.sum_le_sum fun age _ => ?_
      by_cases hg : ageGood (U := C.U) H R α (detAgeRun C.B w).2.2 age
      · have hsafe : RCWindowOK l h ((h ^ k - l ^ k) / 2 + δ) w
            (A.read () ((detAgeRun C.B w).1, (detAgeRun C.B w).2.1, age)) :=
          rcMorris_read_safe hl hh pk C cut hαpos w hg
        simp [hg, hsafe]
      · simp only [hg, ite_false]
        split
        · exact ageDist_nonneg hαpos C.U R (detAgeRun C.B w).2.2 age
        · exact le_rfl
    exact hfail.trans (ageDist_fail_bound C.positive hRpos hαpos hαhalf hcap hη_bound _)
  · have hcard : Fintype.card ((Fin (C.B + 1) → Bool) × Bool × MorrisAge C.U R) =
        K0 * (1 + (2 * C.U + 1) + (R + 1)) := by
      simp [K0, MorrisAge]
      ring
    rw [hcard]
    have hmpos := RCFull.M_pos δ
    have hlogH : H.log2 = (RCFull.M δ).log2 + d := RCFull.log2_dilate (RCFull.M δ) hmpos.ne' d
    let Nη := Nat.ceil (1 / η)
    have hNη_ge : 1 ≤ Nη := Nat.ceil_pos.mpr (one_div_pos.mpr hη)
    have hq_le : q ≤ cα * Nη := by
      have h1a : 1 / α = max 2 (8 * (C.U : ℝ) ^ 2 / η) := by
        dsimp [α, ε]
        by_cases hcmp : (1 : ℝ) / 2 ≤ 2 * η * (1 / (4 * (C.U : ℝ))) ^ 2
        · rw [min_eq_left hcmp, max_eq_left]
          · norm_num
          · rw [div_le_iff₀ hη]
            have h4u : (1 : ℝ) ≤ (4 * (C.U : ℝ)) ^ 2 := by nlinarith [hU1]
            have hcancel : (2 * η * (1 / (4 * (C.U : ℝ))) ^ 2) * (4 * (C.U : ℝ)) ^ 2 = 2 * η := by
              field_simp [hUpos.ne']
            nlinarith [h4u]
        · push Not at hcmp
          rw [min_eq_right hcmp.le, max_eq_right]
          · field_simp [hUpos.ne', hη.ne']; ring
          · rw [le_div_iff₀ hη]
            have h1 : (2 : ℝ) * (2 * η * (1 / (4 * (C.U : ℝ))) ^ 2) < 1 := by linarith
            calc
              (2 : ℝ) * η = 2 * η * 1 := by ring
              _ ≤ 8 * (C.U : ℝ) ^ 2 := by
                nlinarith [show (4 * (C.U : ℝ)) ^ 2 * (1 / (4 * (C.U : ℝ))) ^ 2 = 1 by
                  field_simp [hUpos.ne']]
      have h1a_le : 1 / α ≤ ((cα * Nη : ℕ) : ℝ) := by
        rw [h1a]
        have hNηR : 1 / η ≤ (Nη : ℝ) := Nat.le_ceil _
        have hNη1 : (1 : ℝ) ≤ (Nη : ℝ) := by exact_mod_cast hNη_ge
        apply max_le
        · dsimp [cα]; norm_cast; nlinarith [hNη_ge]
        · dsimp [cα]
          push_cast
          have h8 : 8 * (C.U : ℝ) ^ 2 / η = 8 * (C.U : ℝ) ^ 2 * (1 / η) := by ring
          rw [h8]
          nlinarith [mul_le_mul_of_nonneg_left hNηR (by positivity : 0 ≤ 8 * (C.U : ℝ) ^ 2), hNη1]
      exact Nat.ceil_le.mpr h1a_le
    have hL_ge : 1 ≤ RCFull.L δ := by simp [RCFull.L]
    have hR_le : R ≤ cα * Nη * (d + 2) * RCFull.L δ := by
      dsimp [R]
      rw [hlogH]
      have hlog : (RCFull.M δ).log2 + d + 2 ≤ (d + 2) * RCFull.L δ := by
        dsimp [RCFull.L]
        nlinarith [Nat.zero_le ((RCFull.M δ).log2), Nat.zero_le d]
      calc
        q * ((RCFull.M δ).log2 + d + 2) ≤ (cα * Nη) * ((d + 2) * RCFull.L δ) :=
          Nat.mul_le_mul hq_le hlog
        _ = cα * Nη * (d + 2) * RCFull.L δ := by ring
    have hsum : 1 + (2 * C.U + 1) + (R + 1) ≤ (2 * C.U + 3 + (cα + 1) * (d + 2)) * Nη * RCFull.L δ := by
      have h1 : 2 * C.U + 3 ≤ (2 * C.U + 3) * (Nη * RCFull.L δ) := by
        nlinarith [Nat.mul_le_mul hNη_ge hL_ge]
      have h2 : R + 1 ≤ (cα + 1) * (d + 2) * (Nη * RCFull.L δ) := by
        have : 1 ≤ (d + 2) * (Nη * RCFull.L δ) := by nlinarith [Nat.mul_le_mul hNη_ge hL_ge]
        nlinarith [hR_le]
      nlinarith
    calc
      K0 * (1 + (2 * C.U + 1) + (R + 1))
          ≤ K0 * ((2 * C.U + 3 + (cα + 1) * (d + 2)) * Nη * RCFull.L δ) :=
            Nat.mul_le_mul_left K0 hsum
      _ = c * Nη * RCFull.L δ := by dsimp [c]; ring

/-! ## Part B: Transported max-of-Geom(1/2) sketch for power-law filters -/

private theorem ite_true_eq {α : Type*} {P : Prop} [Decidable P] {a b : α} (h : P) :
    (if P then a else b) = a := by
  split <;> [rfl; contradiction]

private theorem ite_false_eq {α : Type*} {P : Prop} [Decidable P] {a b : α} (h : ¬ P) :
    (if P then a else b) = b := by
  split <;> [contradiction; rfl]

def cdfBase (B : ℕ) (k : Fin (B + 2)) : ℝ :=
  if k.val = 0 then 0
  else if k.val ≤ B then 1 - (1 / 2 : ℝ) ^ k.val
  else 1

private theorem cdfBase_nonneg (B : ℕ) (k : Fin (B + 2)) : 0 ≤ cdfBase B k := by
  unfold cdfBase
  split
  · exact le_rfl
  · split
    · have hpow : (1 / 2 : ℝ) ^ k.val ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      linarith
    · exact zero_le_one

private theorem cdfBase_le_one (B : ℕ) (k : Fin (B + 2)) : cdfBase B k ≤ 1 := by
  unfold cdfBase
  split
  · exact zero_le_one
  · split
    · have hpow : 0 ≤ (1 / 2 : ℝ) ^ k.val := by positivity
      linarith
    · exact le_rfl

private theorem cdfBase_mono (B : ℕ) {j k : Fin (B + 2)} (hjk : j ≤ k) :
    cdfBase B j ≤ cdfBase B k := by
  have hval : j.val ≤ k.val := hjk
  unfold cdfBase
  by_cases hj0 : j.val = 0
  · simp only [hj0, ite_true]
    exact cdfBase_nonneg B k
  · have hk0 : k.val ≠ 0 := by omega
    simp only [hj0, hk0, ite_false]
    by_cases hjB : j.val ≤ B
    · simp only [hjB, ite_true]
      by_cases hkB : k.val ≤ B
      · simp only [hkB, ite_true]
        have hpow : (1 / 2 : ℝ) ^ k.val ≤ (1 / 2 : ℝ) ^ j.val :=
          pow_le_pow_of_le_one (by norm_num) (by norm_num) hval
        linarith
      · simp only [hkB, ite_false]
        have hpow : 0 ≤ (1 / 2 : ℝ) ^ j.val := by positivity
        linarith
    · have hkB : ¬ k.val ≤ B := by omega
      simp only [hjB, hkB, ite_false, le_rfl]

private theorem cdfBase_top (B : ℕ) : cdfBase B ⟨B + 1, Nat.lt_succ_self (B + 1)⟩ = 1 := by
  unfold cdfBase
  simp

def maxGeomPMF (B c : ℕ) (k : Fin (B + 2)) : ℝ :=
  if k.val = 0 then (0 : ℝ) ^ c
  else (cdfBase B k) ^ c - (cdfBase B ⟨k.val - 1, by omega⟩) ^ c

theorem maxGeomPMF_nonneg (B c : ℕ) (k : Fin (B + 2)) : 0 ≤ maxGeomPMF B c k := by
  unfold maxGeomPMF
  by_cases hk0 : k.val = 0
  · simp only [hk0, ite_true]; positivity
  · simp only [hk0, ite_false]
    have hle : (⟨k.val - 1, by omega⟩ : Fin (B + 2)) ≤ k := Nat.sub_le k.val 1
    have hpow := pow_le_pow_left₀ (cdfBase_nonneg B _) (cdfBase_mono B hle) c
    linarith

private theorem maxGeomPMF_sum_range (B c : ℕ) :
    ∀ m (hm : m < B + 2),
      (∑ j : Fin (B + 2), if j.val ≤ m then maxGeomPMF B c j else 0) = (cdfBase B ⟨m, hm⟩) ^ c
  | 0, hm => by
    have hrew : ∀ j : Fin (B + 2),
        (if j.val ≤ 0 then maxGeomPMF B c j else 0) =
        if j = 0 then maxGeomPMF B c 0 else 0 := by
      intro j
      by_cases hj : j = 0
      · subst hj; simp
      · have hne : ¬ j.val ≤ 0 := fun h => hj (Fin.ext (Nat.eq_zero_of_le_zero h))
        rw [ite_false_eq hne, ite_false_eq hj]
    simp_rw [hrew, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    simp [maxGeomPMF, cdfBase]
  | m + 1, hm => by
    have ih := maxGeomPMF_sum_range B c m (by omega)
    have hstep :
        (∑ j : Fin (B + 2), if j.val ≤ m + 1 then maxGeomPMF B c j else 0) =
        (∑ j : Fin (B + 2), if j.val ≤ m then maxGeomPMF B c j else 0) +
          maxGeomPMF B c ⟨m + 1, hm⟩ := by
      have hpt : ∀ j : Fin (B + 2),
          (if j.val ≤ m + 1 then maxGeomPMF B c j else 0) =
          (if j.val ≤ m then maxGeomPMF B c j else 0) +
            if j = ⟨m + 1, hm⟩ then maxGeomPMF B c ⟨m + 1, hm⟩ else 0 := by
        intro j
        by_cases hj : j = ⟨m + 1, hm⟩
        · subst hj
          have hle : ¬ m + 1 ≤ m := Nat.not_succ_le_self m
          simp [hle]
        · have hlt : j.val ≤ m + 1 ↔ j.val ≤ m := by
            have hne : j.val ≠ m + 1 := fun h => hj (Fin.ext h)
            omega
          by_cases hm1 : j.val ≤ m + 1
          · have hm0 : j.val ≤ m := hlt.mp hm1
            simp [hj, hm1, hm0]
          · have hm0 : ¬ j.val ≤ m := fun h => hm1 (hlt.mpr h)
            simp [hj, hm1, hm0]
      rw [Finset.sum_congr rfl (fun j _ => hpt j), Finset.sum_add_distrib, Finset.sum_ite_eq']
      simp only [Finset.mem_univ, ite_true]
    rw [hstep, ih]
    unfold maxGeomPMF
    have h0 : ¬ m + 1 = 0 := by omega
    simp only [h0, ite_false, Nat.add_sub_cancel]
    ring

theorem maxGeomPMF_cdf (B c : ℕ) (y : Fin (B + 2)) :
    (∑ x : Fin (B + 2), if x ≤ y then maxGeomPMF B c x else 0) = (cdfBase B y) ^ c := by
  simpa using maxGeomPMF_sum_range B c y.val y.isLt

theorem maxGeomPMF_sum (B c : ℕ) : ∑ x : Fin (B + 2), maxGeomPMF B c x = 1 := by
  have hcdf := maxGeomPMF_cdf B c ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
  have hall : ∀ x : Fin (B + 2), x ≤ (⟨B + 1, Nat.lt_succ_self (B + 1)⟩ : Fin (B + 2)) := by
    intro x
    change x.val ≤ B + 1
    omega
  simp only [hall, ite_true] at hcdf
  rw [hcdf, cdfBase_top, one_pow]

def geomEst {B : ℕ} (k : Fin (B + 2)) : ℝ :=
  if k.val = 0 then 0 else (2 : ℝ) ^ (k.val - 1)

private theorem one_sub_mul_le_pow_self {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    ∀ n : ℕ, 1 - (n : ℝ) * x ≤ (1 - x) ^ n
  | 0 => by simp
  | n + 1 => by
    have ih := one_sub_mul_le_pow_self hx0 hx1 n
    have h1x : 0 ≤ 1 - x := by linarith
    have hmul : (1 - (n : ℝ) * x) * (1 - x) ≤ (1 - x) ^ n * (1 - x) :=
      mul_le_mul_of_nonneg_right ih h1x
    have hsq : 0 ≤ (n : ℝ) * x ^ 2 := by positivity
    rw [pow_succ, Nat.cast_add, Nat.cast_one]
    linarith

private theorem exp_half_ge_self (lam : ℝ) : lam ≤ Real.exp (lam / 2) := by
  by_cases h0 : lam ≤ 0
  · exact h0.trans (Real.exp_pos _).le
  · push Not at h0
    have hexp := Real.sum_le_exp_of_nonneg (by linarith : 0 ≤ lam / 2) 3
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
      Nat.factorial_zero, Nat.cast_one, pow_zero, div_one, Nat.factorial_one, pow_one,
      Nat.factorial_two, Nat.cast_ofNat] at hexp
    have hsq : 0 ≤ (lam - 2) ^ 2 / 8 + 1 / 2 := by positivity
    nlinarith

private theorem maxGeomPMF_upper_tail {B c : ℕ} (hc : 1 ≤ c) {lam : ℝ} (hlam : 1 ≤ lam) :
    ∑ k : Fin (B + 2), (if (c : ℝ) * lam < geomEst k then maxGeomPMF B c k else 0) ≤ 1 / lam := by
  let S : Finset (Fin (B + 2)) := Finset.univ.filter (fun k => (c : ℝ) * lam < geomEst k)
  by_cases hS : S.Nonempty
  · let SV : Finset ℕ := S.image Fin.val
    have hSV : SV.Nonempty := hS.image Fin.val
    let m0 : ℕ := SV.min' hSV
    have hm0_mem : m0 ∈ SV := Finset.min'_mem SV hSV
    obtain ⟨k0, hk0S, hk0val⟩ := Finset.mem_image.mp hm0_mem
    have hk0_gt : (c : ℝ) * lam < geomEst k0 := (Finset.mem_filter.mp hk0S).2
    have hm0_ge2 : 2 ≤ m0 := by
      by_contra! hlt
      have hk0_le : k0.val ≤ 1 := by omega
      have hgest : geomEst k0 ≤ 1 := by
        unfold geomEst
        by_cases hz : k0.val = 0
        · simp [hz]
        · have hv1 : k0.val = 1 := by omega
          simp [hv1]
      have hcR : (1 : ℝ) ≤ (c : ℝ) := by exact_mod_cast hc
      have hcl : 1 ≤ (c : ℝ) * lam := by nlinarith
      linarith
    have hm0_le : m0 ≤ B + 1 := by omega
    let prev : Fin (B + 2) := ⟨m0 - 1, by omega⟩
    have hsum_le :
        (∑ k : Fin (B + 2), if (c : ℝ) * lam < geomEst k then maxGeomPMF B c k else 0) ≤
        ∑ k : Fin (B + 2), if ¬ k ≤ prev then maxGeomPMF B c k else 0 := by
      refine Finset.sum_le_sum fun k _ => ?_
      by_cases hgt : (c : ℝ) * lam < geomEst k
      · have hkS : k ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ k, hgt⟩
        have hkSV : k.val ∈ SV := Finset.mem_image_of_mem Fin.val hkS
        have hm0k : m0 ≤ k.val := Finset.min'_le SV k.val hkSV
        have hnot : ¬ k ≤ prev := by
          change ¬ k.val ≤ m0 - 1
          omega
        simp [hgt, hnot]
      · simp only [hgt, ite_false]
        split
        · exact maxGeomPMF_nonneg B c k
        · exact le_rfl
    have hsplit :
        (∑ k : Fin (B + 2), if k ≤ prev then maxGeomPMF B c k else 0) +
        (∑ k : Fin (B + 2), if ¬ k ≤ prev then maxGeomPMF B c k else 0) =
        ∑ k : Fin (B + 2), maxGeomPMF B c k := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => ?_
      split <;> ring
    rw [maxGeomPMF_cdf, maxGeomPMF_sum] at hsplit
    have hcdf : (1 : ℝ) - (1 / 2 : ℝ) ^ (m0 - 1) = cdfBase B prev := by
      unfold cdfBase
      have hp0 : ¬ prev.val = 0 := by dsimp [prev]; omega
      have hpB : prev.val ≤ B := by dsimp [prev]; omega
      simp [prev, hp0, hpB]
    have hx0 : (0 : ℝ) ≤ (1 / 2 : ℝ) ^ (m0 - 1) := by positivity
    have hx1 : (1 / 2 : ℝ) ^ (m0 - 1) ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    have hber := one_sub_mul_le_pow_self hx0 hx1 c
    rw [hcdf] at hber
    have hk0_pow : (c : ℝ) * lam < (2 : ℝ) ^ (m0 - 1) := by
      have hge : geomEst k0 = (2 : ℝ) ^ (m0 - 1) := by
        unfold geomEst
        have hm0nz : m0 ≠ 0 := by omega
        rw [hk0val, ite_false_eq hm0nz]
      rwa [← hge]
    have hc_pos : (0 : ℝ) < (c : ℝ) := by exact_mod_cast hc
    have hpow2_pos : (0 : ℝ) < (2 : ℝ) ^ (m0 - 1) := by positivity
    have hcx : (c : ℝ) * (1 / 2 : ℝ) ^ (m0 - 1) ≤ 1 / lam := by
      have hrew : (1 / 2 : ℝ) ^ (m0 - 1) = 1 / (2 : ℝ) ^ (m0 - 1) := by rw [div_pow, one_pow]
      rw [hrew]
      rw [← div_eq_mul_one_div, div_le_div_iff₀ hpow2_pos (by linarith)]
      nlinarith
    linarith
  · have hzero : ∀ k : Fin (B + 2),
        (if (c : ℝ) * lam < geomEst k then maxGeomPMF B c k else 0) = 0 := by
      intro k
      have hk : ¬ (c : ℝ) * lam < geomEst k := fun h =>
        hS ⟨k, Finset.mem_filter.mpr ⟨Finset.mem_univ k, h⟩⟩
      simp [hk]
    simp only [hzero, Finset.sum_const_zero]
    positivity

private theorem maxGeomPMF_lower_tail {B c : ℕ} (hc : 1 ≤ c) (hcB : c ≤ 2 ^ B)
    {lam : ℝ} (hlam : 1 ≤ lam) :
    ∑ k : Fin (B + 2), (if geomEst k < (c : ℝ) / lam then maxGeomPMF B c k else 0) ≤ 1 / lam := by
  by_cases h1 : (c : ℝ) / lam ≤ 1
  · have hzero : ∀ k : Fin (B + 2),
        (if geomEst k < (c : ℝ) / lam then maxGeomPMF B c k else 0) = 0 := by
      intro k
      by_cases hk0 : k.val = 0
      · unfold maxGeomPMF
        have hcnz : c ≠ 0 := by omega
        simp [hk0, hcnz]
      · have hge1 : 1 ≤ geomEst k := by
          unfold geomEst
          simp only [hk0, ite_false]
          exact one_le_pow₀ (by norm_num)
        have hnot : ¬ geomEst k < (c : ℝ) / lam := by linarith
        simp [hnot]
    simp only [hzero, Finset.sum_const_zero]
    positivity
  · push Not at h1
    let S : Finset (Fin (B + 2)) := Finset.univ.filter (fun k => geomEst k < (c : ℝ) / lam)
    let k1Fin : Fin (B + 2) := ⟨1, by omega⟩
    have hk1S : k1Fin ∈ S := by
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      simpa [k1Fin, geomEst] using h1
    have hS : S.Nonempty := ⟨k1Fin, hk1S⟩
    let SV : Finset ℕ := S.image Fin.val
    have hSV : SV.Nonempty := hS.image Fin.val
    let m1 : ℕ := SV.max' hSV
    have hm1_mem : m1 ∈ SV := Finset.max'_mem SV hSV
    obtain ⟨kMax, hkMaxS, hkMaxVal⟩ := Finset.mem_image.mp hm1_mem
    have hkMax_lt : geomEst kMax < (c : ℝ) / lam := (Finset.mem_filter.mp hkMaxS).2
    have hm1_ge1 : 1 ≤ m1 := by
      have hk1SV : 1 ∈ SV := Finset.mem_image.mpr ⟨k1Fin, hk1S, rfl⟩
      exact Finset.le_max' SV 1 hk1SV
    have hkTop_not : ¬ (⟨B + 1, Nat.lt_succ_self (B + 1)⟩ : Fin (B + 2)) ∈ S := by
      intro hmem
      have hlt := (Finset.mem_filter.mp hmem).2
      have hgest : geomEst (⟨B + 1, Nat.lt_succ_self (B + 1)⟩ : Fin (B + 2)) = (2 : ℝ) ^ B := by
        simp [geomEst]
      have hc2B : (c : ℝ) ≤ (2 : ℝ) ^ B := by exact_mod_cast hcB
      have hcl : (c : ℝ) / lam ≤ (c : ℝ) := div_le_self (by positivity) hlam
      linarith
    have hm1_leB : m1 ≤ B := by
      by_contra! hgt
      have hkMax_ltB : kMax.val < B + 2 := kMax.isLt
      have hval_eq : kMax.val = B + 1 := by omega
      have hkMax_eq : kMax = ⟨B + 1, Nat.lt_succ_self (B + 1)⟩ := Fin.ext hval_eq
      exact hkTop_not (hkMax_eq ▸ hkMaxS)
    have hsum_le :
        (∑ k : Fin (B + 2), if geomEst k < (c : ℝ) / lam then maxGeomPMF B c k else 0) ≤
        ∑ k : Fin (B + 2), if k ≤ kMax then maxGeomPMF B c k else 0 := by
      refine Finset.sum_le_sum fun k _ => ?_
      by_cases hlt : geomEst k < (c : ℝ) / lam
      · have hkS : k ∈ S := Finset.mem_filter.mpr ⟨Finset.mem_univ k, hlt⟩
        have hkSV : k.val ∈ SV := Finset.mem_image_of_mem Fin.val hkS
        have hkm : k.val ≤ m1 := Finset.le_max' SV k.val hkSV
        have hk_le : k ≤ kMax := by change k.val ≤ kMax.val; omega
        simp [hlt, hk_le]
      · simp only [hlt, ite_false]
        split
        · exact maxGeomPMF_nonneg B c k
        · exact le_rfl
    rw [maxGeomPMF_cdf] at hsum_le
    have hcdf : cdfBase B kMax = 1 - (1 / 2 : ℝ) ^ m1 := by
      unfold cdfBase
      have hm1nz : m1 ≠ 0 := by omega
      rw [hkMaxVal, ite_false_eq hm1nz, ite_true_eq hm1_leB]
    rw [hcdf] at hsum_le
    have hx_nonneg : 0 ≤ 1 - (1 / 2 : ℝ) ^ m1 := by
      have : (1 / 2 : ℝ) ^ m1 ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      linarith
    have hexp1 : 1 - (1 / 2 : ℝ) ^ m1 ≤ Real.exp (-((1 / 2 : ℝ) ^ m1)) := by
      have h := Real.add_one_le_exp (-((1 / 2 : ℝ) ^ m1))
      linarith
    have hpow_exp : (1 - (1 / 2 : ℝ) ^ m1) ^ c ≤ Real.exp (-((c : ℝ) * (1 / 2 : ℝ) ^ m1)) := by
      calc
        (1 - (1 / 2 : ℝ) ^ m1) ^ c ≤ (Real.exp (-((1 / 2 : ℝ) ^ m1))) ^ c :=
          pow_le_pow_left₀ hx_nonneg hexp1 c
        _ = Real.exp ((c : ℝ) * (-((1 / 2 : ℝ) ^ m1))) := by rw [← Real.exp_natCast_mul]
        _ = Real.exp (-((c : ℝ) * (1 / 2 : ℝ) ^ m1)) := by ring_nf
    have hm1_pow : (2 : ℝ) ^ (m1 - 1) < (c : ℝ) / lam := by
      have hge : geomEst kMax = (2 : ℝ) ^ (m1 - 1) := by
        unfold geomEst
        have hm1nz : m1 ≠ 0 := by omega
        rw [hkMaxVal, ite_false_eq hm1nz]
      rwa [← hge]
    have h2m1 : (2 : ℝ) ^ m1 < 2 * ((c : ℝ) / lam) := by
      have hm1_eq : m1 = (m1 - 1) + 1 := by omega
      rw [hm1_eq, pow_succ']
      linarith
    have hcx_gt : lam / 2 < (c : ℝ) * (1 / 2 : ℝ) ^ m1 := by
      have hrew : (1 / 2 : ℝ) ^ m1 = 1 / (2 : ℝ) ^ m1 := by rw [div_pow, one_pow]
      rw [hrew, ← div_eq_mul_one_div, lt_div_iff₀ (by positivity)]
      have hc0 : (0 : ℝ) < (c : ℝ) := by exact_mod_cast hc
      have hmul := mul_lt_mul_of_pos_left h2m1 (show 0 < lam / 2 by linarith)
      have hlid : lam / 2 * (2 * ((c : ℝ) / lam)) = (c : ℝ) := by
        field_simp [show lam ≠ 0 by linarith]
      linarith
    have hexp_le : Real.exp (-((c : ℝ) * (1 / 2 : ℝ) ^ m1)) ≤ Real.exp (-(lam / 2)) :=
      Real.exp_le_exp.mpr (by linarith)
    have hexp_lam : Real.exp (-(lam / 2)) ≤ 1 / lam := by
      rw [Real.exp_neg, one_div]
      exact inv_anti₀ (by linarith) (exp_half_ge_self lam)
    exact hsum_le.trans (hpow_exp.trans (hexp_le.trans hexp_lam))

theorem maxGeomPMF_tail {B c : ℕ} (hcB : c ≤ 2 ^ B) {lam : ℝ} (hlam : 1 ≤ lam) :
    ∑ k : Fin (B + 2),
      (if (c : ℝ) / lam ≤ geomEst k ∧ geomEst k ≤ (c : ℝ) * lam then 0 else maxGeomPMF B c k) ≤
    2 / lam := by
  by_cases hc : c = 0
  · subst hc
    have hzero : ∀ k : Fin (B + 2),
        (if ((0 : ℕ) : ℝ) / lam ≤ geomEst k ∧ geomEst k ≤ ((0 : ℕ) : ℝ) * lam then 0 else maxGeomPMF B 0 k) = 0 := by
      intro k
      simp only [Nat.cast_zero]
      by_cases hk0 : k.val = 0
      · have h0 : geomEst k = 0 := by simp [geomEst, hk0]
        simp [h0]
      · have hpmf0 : maxGeomPMF B 0 k = 0 := by
          unfold maxGeomPMF
          simp [hk0]
        rw [hpmf0, ite_self]
    rw [Finset.sum_congr rfl fun k _ => hzero k, Finset.sum_const_zero]
    positivity
  · have hcpos : 1 ≤ c := Nat.pos_of_ne_zero hc
    have hsplit :
        (∑ k : Fin (B + 2),
          if (c : ℝ) / lam ≤ geomEst k ∧ geomEst k ≤ (c : ℝ) * lam then 0 else maxGeomPMF B c k) ≤
        (∑ k : Fin (B + 2), if geomEst k < (c : ℝ) / lam then maxGeomPMF B c k else 0) +
        (∑ k : Fin (B + 2), if (c : ℝ) * lam < geomEst k then maxGeomPMF B c k else 0) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun k _ => ?_
      have hnn := maxGeomPMF_nonneg B c k
      by_cases hgood : (c : ℝ) / lam ≤ geomEst k ∧ geomEst k ≤ (c : ℝ) * lam
      · rw [ite_true_eq hgood]
        have hn1 : ¬ geomEst k < (c : ℝ) / lam := not_lt.mpr hgood.1
        have hn2 : ¬ (c : ℝ) * lam < geomEst k := not_lt.mpr hgood.2
        simp [hn1, hn2]
      · rw [ite_false_eq hgood]
        rcases lt_or_ge (geomEst k) ((c : ℝ) / lam) with hlo | hge
        · have hnn2 : 0 ≤ if (c : ℝ) * lam < geomEst k then maxGeomPMF B c k else 0 := by
            split <;> [exact hnn; exact le_rfl]
          rw [ite_true_eq hlo]
          linarith
        · have hhi : (c : ℝ) * lam < geomEst k := by
            by_contra! hle
            exact hgood ⟨hge, hle⟩
          have hnn1 : 0 ≤ if geomEst k < (c : ℝ) / lam then maxGeomPMF B c k else 0 := by
            split <;> [exact hnn; exact le_rfl]
          rw [ite_true_eq hhi]
          linarith
    have h1 := maxGeomPMF_lower_tail (B := B) hcpos hcB hlam
    have h2 := maxGeomPMF_upper_tail (B := B) hcpos hlam
    exact (hsplit.trans (add_le_add h1 h2)).trans_eq (by ring)

/-! ### Finite product CDF uniqueness -/

private theorem cdf_unique_1d (B : ℕ) (f g : Fin (B + 2) → ℝ)
    (hcdf : ∀ y : Fin (B + 2),
      (∑ x : Fin (B + 2), if x ≤ y then f x else 0) =
      (∑ x : Fin (B + 2), if x ≤ y then g x else 0)) :
    ∀ x : Fin (B + 2), f x = g x := by
  intro x
  have hstrong : ∀ m (hm : m < B + 2), f ⟨m, hm⟩ = g ⟨m, hm⟩ := by
    intro m
    induction m using Nat.strong_induction_on with
    | ind m ih =>
      intro hm
      let xm : Fin (B + 2) := ⟨m, hm⟩
      have heq := hcdf xm
      have hsplit (h : Fin (B + 2) → ℝ) :
          (∑ x : Fin (B + 2), if x ≤ xm then h x else 0) =
          h xm + ∑ x : Fin (B + 2), if x.val < m then h x else 0 := by
        have hstep : ∀ x : Fin (B + 2),
            (if x ≤ xm then h x else 0) =
            (if x = xm then h xm else 0) + (if x.val < m then h x else 0) := by
          intro x
          by_cases hx : x = xm
          · subst hx; simp [xm]
          · have hlt : x ≤ xm ↔ x.val < m := by
              change x.val ≤ m ↔ x.val < m
              have hne : x.val ≠ m := fun hv => hx (Fin.ext hv)
              omega
            by_cases hxle : x ≤ xm
            · have hxlt : x.val < m := hlt.mp hxle
              simp [hx, hxle, hxlt]
            · have hxlt : ¬ x.val < m := fun hlt' => hxle (hlt.mpr hlt')
              simp [hx, hxle, hxlt]
        rw [Finset.sum_congr rfl (fun x _ => hstep x), Finset.sum_add_distrib, Finset.sum_ite_eq']
        simp only [Finset.mem_univ, ite_true]
      rw [hsplit f, hsplit g] at heq
      have hprev :
          (∑ x : Fin (B + 2), if x.val < m then f x else 0) =
          ∑ x : Fin (B + 2), if x.val < m then g x else 0 := by
        refine Finset.sum_congr rfl fun x _ => ?_
        by_cases hxlt : x.val < m
        · have hx_eq : x = ⟨x.val, x.isLt⟩ := rfl
          simp only [hxlt, ite_true]
          rw [hx_eq]
          exact ih x.val hxlt x.isLt
        · simp [hxlt]
      linarith
  exact hstrong x.val x.isLt

private def finConsEquiv (α : Type) (m : ℕ) :
    (α × (Fin m → α)) ≃ (Fin (m + 1) → α) where
  toFun p := Fin.cons p.1 p.2
  invFun v := (v 0, fun i => v i.succ)
  left_inv p := by
    ext x
    · simp
    · simp
  right_inv v := by
    ext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp

private theorem cdf_unique_fin (B : ℕ) :
    ∀ (m : ℕ) (f g : (Fin m → Fin (B + 2)) → ℝ),
      (∀ y : Fin m → Fin (B + 2),
        (∑ x : Fin m → Fin (B + 2), if ∀ i, x i ≤ y i then f x else 0) =
        (∑ x : Fin m → Fin (B + 2), if ∀ i, x i ≤ y i then g x else 0)) →
      ∀ x : Fin m → Fin (B + 2), f x = g x
  | 0, f, g, hcdf, x => by
    have h0 := hcdf x
    have hfin : ∀ z : Fin 0 → Fin (B + 2), z = x := fun z => funext fun i => Fin.elim0 i
    simp [hfin] at h0
    exact h0
  | m + 1, f, g, hcdf, x => by
    let e := finConsEquiv (Fin (B + 2)) m
    have hfirst (r0 : Fin (B + 2)) (yTail : Fin m → Fin (B + 2)) :
        (∑ r : Fin (B + 2), if r ≤ r0 then
          ∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then f (Fin.cons r xs) else 0
        else 0) =
        ∑ r : Fin (B + 2), if r ≤ r0 then
          ∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then g (Fin.cons r xs) else 0
        else 0 := by
      have hrewrite (h : (Fin (m + 1) → Fin (B + 2)) → ℝ) :
          (∑ r : Fin (B + 2), if r ≤ r0 then
            ∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then h (Fin.cons r xs) else 0
          else 0) =
          ∑ v : Fin (m + 1) → Fin (B + 2),
            if ∀ i, v i ≤ (Fin.cons r0 yTail : Fin (m + 1) → Fin (B + 2)) i then h v else 0 := by
        rw [← Fintype.sum_equiv e
          (fun p => if ∀ i, e p i ≤ (Fin.cons r0 yTail : Fin (m + 1) → Fin (B + 2)) i then h (e p) else 0)
          (fun v => if ∀ i, v i ≤ (Fin.cons r0 yTail : Fin (m + 1) → Fin (B + 2)) i then h v else 0)
          (fun _ => rfl)]
        rw [Fintype.sum_prod_type]
        refine Finset.sum_congr rfl fun r _ => ?_
        by_cases hr : r ≤ r0
        · simp only [hr, ite_true]
          refine Finset.sum_congr rfl fun xs _ => ?_
          have hiff : (∀ i : Fin m, xs i ≤ yTail i) ↔
              (∀ i : Fin (m + 1), e (r, xs) i ≤ (Fin.cons r0 yTail : Fin (m + 1) → Fin (B + 2)) i) := by
            constructor
            · intro h i
              refine Fin.cases ?_ (fun j => ?_) i
              · exact hr
              · exact h j
            · intro h j
              exact h j.succ
          by_cases hxs : ∀ i : Fin m, xs i ≤ yTail i
          · rw [ite_true_eq hxs, ite_true_eq (hiff.mp hxs)]
            dsimp only [e, finConsEquiv, Equiv.coe_fn_mk]
          · have hnx : ¬ ∀ i : Fin (m + 1), e (r, xs) i ≤ (Fin.cons r0 yTail : Fin (m + 1) → Fin (B + 2)) i :=
              fun h => hxs (hiff.mpr h)
            rw [ite_false_eq hxs, ite_false_eq hnx]
        · simp only [hr, ite_false]
          refine (Finset.sum_eq_zero fun xs _ => ?_).symm
          have hnot : ¬ (∀ i : Fin (m + 1),
              e (r, xs) i ≤ (Fin.cons r0 yTail : Fin (m + 1) → Fin (B + 2)) i) := fun h =>
            hr (h 0)
          simp [hnot]
      rw [hrewrite f, hrewrite g]
      exact hcdf (Fin.cons r0 yTail)
    have htail : ∀ (r : Fin (B + 2)) (yTail : Fin m → Fin (B + 2)),
        (∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then f (Fin.cons r xs) else 0) =
        ∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then g (Fin.cons r xs) else 0 := by
      intro r yTail
      exact cdf_unique_1d B
        (fun r' => ∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then f (Fin.cons r' xs) else 0)
        (fun r' => ∑ xs : Fin m → Fin (B + 2), if ∀ i, xs i ≤ yTail i then g (Fin.cons r' xs) else 0)
        (fun r0 => hfirst r0 yTail) r
    have hx_eq : x = Fin.cons (x 0) (fun i => x i.succ) := by
      ext i
      refine Fin.cases ?_ (fun j => ?_) i <;> simp
    rw [hx_eq]
    exact cdf_unique_fin B m (fun xs => f (Fin.cons (x 0) xs)) (fun xs => g (Fin.cons (x 0) xs))
      (fun yTail => htail (x 0) yTail) (fun i => x i.succ)

theorem cdf_unique {Idx : Type} [Fintype Idx] [DecidableEq Idx] (B : ℕ) (f g : (Idx → Fin (B + 2)) → ℝ)
    (hcdf : ∀ y : Idx → Fin (B + 2),
      (∑ x : Idx → Fin (B + 2), if ∀ i, x i ≤ y i then f x else 0) =
      (∑ x : Idx → Fin (B + 2), if ∀ i, x i ≤ y i then g x else 0)) :
    ∀ x : Idx → Fin (B + 2), f x = g x := by
  let eqv := Fintype.equivFin Idx
  let m := Fintype.card Idx
  let E : (Fin m → Fin (B + 2)) ≃ (Idx → Fin (B + 2)) := Equiv.piCongrLeft' (fun _ => Fin (B + 2)) eqv.symm
  have hcdf_fin : ∀ y : Fin m → Fin (B + 2),
      (∑ x : Fin m → Fin (B + 2), if ∀ i, x i ≤ y i then f (E x) else 0) =
      ∑ x : Fin m → Fin (B + 2), if ∀ i, x i ≤ y i then g (E x) else 0 := by
    intro y
    have hre (h : (Idx → Fin (B + 2)) → ℝ) :
        (∑ x : Fin m → Fin (B + 2), if ∀ i, x i ≤ y i then h (E x) else 0) =
        ∑ u : Idx → Fin (B + 2), if ∀ j, u j ≤ E y j then h u else 0 := by
      rw [← Fintype.sum_equiv E
        (fun x => if ∀ j, E x j ≤ E y j then h (E x) else 0)
        (fun u => if ∀ j, u j ≤ E y j then h u else 0)
        (fun _ => rfl)]
      refine Finset.sum_congr rfl fun x _ => ?_
      have hiff : (∀ i, x i ≤ y i) ↔ (∀ j, E x j ≤ E y j) := by
        constructor
        · intro h j; exact h (eqv j)
        · intro h i
          have := h (eqv.symm i)
          simpa [E] using this
      by_cases h1 : ∀ i, x i ≤ y i
      · simp [h1, hiff.mp h1]
      · simp [h1, show ¬ (∀ j, E x j ≤ E y j) from fun h2 => h1 (hiff.mpr h2)]
    rw [hre f, hre g]
    exact hcdf (E y)
  intro x
  have h := cdf_unique_fin B m (fun u => f (E u)) (fun u => g (E u)) hcdf_fin (E.symm x)
  simpa using h

/-! ### Prefix + transported max-Geom(1/2) checkpoint machine -/

theorem advance_mono {P n : ℕ} (L : AgeLadder.Schedule P n) (t : ℕ)
    {i j : Fin n} {si sj : Bool}
    (h : L.advance t (some (j, sj)) = some (i, si)) : j.val ≤ i.val := by
  unfold AgeLadder.Schedule.advance at h
  by_cases hg : L.gate j.val t = true
  · simp only [hg, ite_true] at h
    cases sj
    · simp at h
      rcases h with ⟨rfl, _⟩
      exact le_rfl
    · simp only [ite_true, AgeLadder.Schedule.enter] at h
      by_cases hlt : j.val + 1 < n
      · simp only [hlt, dite_true] at h
        injection h with h1
        have heq := congrArg (fun p : Fin n × Bool => p.1.val) h1
        dsimp at heq
        omega
      · simp only [hlt, dite_false] at h
        cases h
  · simp only [hg] at h
    injection h with h1
    have hji : j = i := congrArg Prod.fst h1
    subst hji
    exact le_rfl

abbrev PrefixRegs {P n : ℕ} (L : AgeLadder.Schedule P n) (Nexact : ℕ) :=
  (i : Fin Nexact) → Bool → Bool → Fin (2 * L.w i.val + 1)

def encodePrefix {P n : ℕ} (L : AgeLadder.Schedule P n) (Nexact : ℕ) (hN : Nexact ≤ n)
    (xs : List (PowerLaw.Atom n)) : PrefixRegs L Nexact := fun i s h =>
  ⟨min (xs.count (some (⟨i.val, lt_of_lt_of_le i.isLt hN⟩, s), h)) (2 * L.w i.val), by omega⟩

theorem prefix_counts_val {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (Nexact : ℕ) (hN : Nexact ≤ n) (p : Fin P) (j : ℕ) (xs : List Bool)
    (i : Fin Nexact) (s h : Bool) :
    (encodePrefix L Nexact hN (PowerLaw.entries L p j xs) i s h).val =
      (PowerLaw.entries L p j xs).count (some (⟨i.val, lt_of_lt_of_le i.isLt hN⟩, s), h) := by
  apply min_eq_left
  have hc := PowerLaw.count_capacity L p ⟨i.val, lt_of_lt_of_le i.isLt hN⟩ s h xs j
  have hw : L.w (⟨i.val, lt_of_lt_of_le i.isLt hN⟩ : Fin n).val = L.w i.val := rfl
  omega

def pushPrefix {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (Nexact : ℕ) (hN : Nexact ≤ n)
    (p : Fin P) (r : PrefixRegs L Nexact) (event : Bool) : PrefixRegs L Nexact := fun i s h =>
  let iFin : Fin n := ⟨i.val, lt_of_lt_of_le i.isLt hN⟩
  let added := if (L.enter 0 p.val, event) = (some (iFin, s), h) then 1 else 0
  let carried := ∑ j : Fin Nexact × Bool,
    if L.advance p.val (some (⟨j.1.val, lt_of_lt_of_le j.1.isLt hN⟩, j.2)) = some (iFin, s)
    then (r j.1 j.2 h).val else 0
  ⟨min (added + carried) (2 * L.w i.val), by omega⟩

theorem pushPrefix_exact {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (Nexact : ℕ) (hN : Nexact ≤ n) (p : Fin P) (xs : List Bool) (event : Bool) :
    pushPrefix L Nexact hN (p + 1)
      (encodePrefix L Nexact hN (PowerLaw.entries L p 0 xs)) event =
    encodePrefix L Nexact hN (PowerLaw.entries L (p + 1) 0 (event :: xs)) := by
  funext i s h
  apply Fin.ext
  unfold pushPrefix
  dsimp only
  set iFin : Fin n := ⟨i.val, lt_of_lt_of_le i.isLt hN⟩
  have hcarry :
      (∑ j : Fin Nexact × Bool,
        if L.advance (p + 1).val (some (⟨j.1.val, lt_of_lt_of_le j.1.isLt hN⟩, j.2)) = some (iFin, s)
        then (encodePrefix L Nexact hN (PowerLaw.entries L p 0 xs) j.1 j.2 h).val else 0) =
      ∑ j : Fin n × Bool,
        if L.advance (p + 1).val (some j) = some (iFin, s)
        then (PowerLaw.entries L p 0 xs).count (some j, h) else 0 := by
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
    have hsplit :
        (∑ jn : Fin n, ∑ jb : Bool,
          if L.advance (p + 1).val (some (jn, jb)) = some (iFin, s)
          then (PowerLaw.entries L p 0 xs).count (some (jn, jb), h) else 0) =
        ∑ jn : Fin n,
          if jn.val < Nexact then
            ∑ jb : Bool,
              if L.advance (p + 1).val (some (jn, jb)) = some (iFin, s)
              then (PowerLaw.entries L p 0 xs).count (some (jn, jb), h) else 0
          else 0 := by
      refine Finset.sum_congr rfl fun jn _ => ?_
      by_cases hlt : jn.val < Nexact
      · simp [hlt]
      · simp only [hlt, ite_false]
        refine Finset.sum_eq_zero fun jb _ => ?_
        have hnot : L.advance (p + 1).val (some (jn, jb)) ≠ some (iFin, s) := by
          intro hEq
          have hmono := advance_mono L (p + 1).val hEq
          have hi : iFin.val < Nexact := i.isLt
          omega
        simp [hnot]
    rw [hsplit]
    rw [← Finset.sum_filter]
    refine Finset.sum_bij (fun j _ => (⟨j.val, lt_of_lt_of_le j.isLt hN⟩ : Fin n)) ?_ ?_ ?_ ?_
    · intro j _; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.isLt⟩
    · intro j1 _ j2 _ hEq; exact Fin.ext (congrArg (Fin.val : Fin n → ℕ) hEq)
    · intro jn hj
      have hjlt : jn.val < Nexact := (Finset.mem_filter.mp hj).2
      refine ⟨⟨jn.val, hjlt⟩, Finset.mem_univ _, Fin.ext rfl⟩
    · intro j _
      refine Finset.sum_congr rfl fun jb _ => ?_
      have hcnt := prefix_counts_val L Nexact hN p 0 xs j jb h
      rw [hcnt]
  rw [hcarry, prefix_counts_val]
  have hcap : (PowerLaw.entries L (p + 1) 0 (event :: xs)).count (some (iFin, s), h) ≤ 2 * L.w i.val := by
    have hc := PowerLaw.count_capacity L (p + 1) iFin s h (event :: xs) 0
    have hw : L.w iFin.val = L.w i.val := rfl
    omega
  rw [← min_eq_left hcap]
  simp only [PowerLaw.entries, PowerLaw.bucket, PowerLaw.entries_tick, List.count_cons,
    beq_iff_eq, PowerLaw.transport_count (L.advance (p + 1).val) rfl]
  rw [Nat.add_comm]

abbrev SketchIdx (n : ℕ) := Fin n × Bool × Bool
abbrev SketchRegs (n B : ℕ) := SketchIdx n → Fin (B + 2)

def pushSketch {P n B : ℕ} (L : AgeLadder.Schedule P n) (p : Fin P)
    (sk : SketchRegs n B) (event : Bool) (bCoin : Fin (B + 2)) : SketchRegs n B := fun idx =>
  let i := idx.1
  let s := idx.2.1
  let h := idx.2.2
  let fresh : Fin (B + 2) := if (L.enter 0 p.val, event) = (some (i, s), h) then bCoin else 0
  let carry : Fin (B + 2) := Finset.univ.sup fun src : Fin n × Bool =>
    if L.advance p.val (some src) = some (i, s) then sk (src.1, src.2, h) else 0
  max fresh carry

def sketchStep {P n B : ℕ} (L : AgeLadder.Schedule P n) (p : Fin P)
    (sk : SketchRegs n B) (event : Bool) (sk' : SketchRegs n B) : ℝ :=
  ∑ bCoin : Fin (B + 2), if pushSketch L p sk event bCoin = sk' then maxGeomPMF B 1 bCoin else 0

private theorem sketchStep_nonneg {P n B : ℕ} (L : AgeLadder.Schedule P n) (p : Fin P)
    (sk : SketchRegs n B) (event : Bool) (sk' : SketchRegs n B) :
    0 ≤ sketchStep L p sk event sk' := by
  refine Finset.sum_nonneg fun bCoin _ => ?_
  split
  · exact maxGeomPMF_nonneg B 1 bCoin
  · exact le_rfl

private theorem sketchStep_sum {P n B : ℕ} (L : AgeLadder.Schedule P n) (p : Fin P)
    (sk : SketchRegs n B) (event : Bool) :
    ∑ sk' : SketchRegs n B, sketchStep L p sk event sk' = 1 := by
  unfold sketchStep
  rw [Finset.sum_comm]
  calc
    ∑ bCoin : Fin (B + 2), ∑ sk' : SketchRegs n B,
        (if pushSketch L p sk event bCoin = sk' then maxGeomPMF B 1 bCoin else 0)
        = ∑ bCoin : Fin (B + 2), maxGeomPMF B 1 bCoin := by
          refine Finset.sum_congr rfl fun bCoin _ => ?_
          have h1 : ∀ sk' : SketchRegs n B,
              (if pushSketch L p sk event bCoin = sk' then maxGeomPMF B 1 bCoin else 0) =
              if sk' = pushSketch L p sk event bCoin then maxGeomPMF B 1 bCoin else 0 :=
            fun sk' => by simp only [eq_comm (a := sk')]
          simp_rw [h1, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    _ = 1 := maxGeomPMF_sum B 1

def sketchProductDist {n : ℕ} (B : ℕ) (counts : SketchIdx n → ℕ) (sk : SketchRegs n B) : ℝ :=
  ∏ idx : SketchIdx n, maxGeomPMF B (counts idx) (sk idx)

private theorem sketchProduct_nonneg {n : ℕ} (B : ℕ) (counts : SketchIdx n → ℕ)
    (sk : SketchRegs n B) : 0 ≤ sketchProductDist B counts sk :=
  Finset.prod_nonneg fun idx _ => maxGeomPMF_nonneg B (counts idx) (sk idx)

private theorem sketchProduct_cdf {n : ℕ} (B : ℕ) (counts : SketchIdx n → ℕ)
    (y : SketchRegs n B) :
    (∑ sk : SketchRegs n B, if ∀ idx, sk idx ≤ y idx then sketchProductDist B counts sk else 0) =
      ∏ idx : SketchIdx n, (cdfBase B (y idx)) ^ (counts idx) := by
  have hrew :
      (∑ sk : SketchRegs n B, if ∀ idx, sk idx ≤ y idx then sketchProductDist B counts sk else 0) =
      ∑ sk : SketchRegs n B, ∏ idx : SketchIdx n,
        (if sk idx ≤ y idx then maxGeomPMF B (counts idx) (sk idx) else 0) := by
    refine Finset.sum_congr rfl fun sk _ => ?_
    by_cases hle : ∀ idx, sk idx ≤ y idx
    · rw [ite_true_eq hle]
      unfold sketchProductDist
      refine Finset.prod_congr rfl fun idx _ => ?_
      rw [ite_true_eq (hle idx)]
    · rw [ite_false_eq hle]
      push Not at hle
      obtain ⟨idx0, hgt0⟩ := hle
      have hn : ¬ sk idx0 ≤ y idx0 := not_le.mpr hgt0
      exact (Finset.prod_eq_zero (Finset.mem_univ idx0) (by simp only [hn, ite_false])).symm
  rw [hrew]
  rw [← Fintype.prod_sum (fun idx k => if k ≤ y idx then maxGeomPMF B (counts idx) k else 0)]
  refine Finset.prod_congr rfl fun idx _ => maxGeomPMF_cdf B (counts idx) (y idx)

private theorem sketchProduct_sum {n : ℕ} (B : ℕ) (counts : SketchIdx n → ℕ) :
    ∑ sk : SketchRegs n B, sketchProductDist B counts sk = 1 := by
  have hcdf := sketchProduct_cdf B counts (fun _ => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩)
  have hall : ∀ (sk : SketchRegs n B) (idx : SketchIdx n),
      sk idx ≤ (⟨B + 1, Nat.lt_succ_self (B + 1)⟩ : Fin (B + 2)) := by
    intro sk idx
    change (sk idx).val ≤ B + 1
    omega
  have hlhs :
      (∑ sk : SketchRegs n B,
        if ∀ idx, sk idx ≤ (⟨B + 1, Nat.lt_succ_self (B + 1)⟩ : Fin (B + 2))
        then sketchProductDist B counts sk else 0) =
      ∑ sk : SketchRegs n B, sketchProductDist B counts sk := by
    refine Finset.sum_congr rfl fun sk _ => ?_
    exact ite_true_eq (hall sk)
  rw [hlhs] at hcdf
  simpa [cdfBase_top] using hcdf

private theorem pushSketch_le_iff {P n B : ℕ} (L : AgeLadder.Schedule P n) (p : Fin P)
    (sk : SketchRegs n B) (event : Bool) (bCoin : Fin (B + 2)) (y : SketchRegs n B) :
    (∀ dst, pushSketch L p sk event bCoin dst ≤ y dst) ↔
      (∀ idx0 : SketchIdx n,
        sk idx0 ≤ match L.advance p.val (some (idx0.1, idx0.2.1)) with
          | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
          | some dst0 => y (dst0.1, dst0.2, idx0.2.2)) ∧
      bCoin ≤ match L.enter 0 p.val with
        | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
        | some dst0 => y (dst0.1, dst0.2, event) := by
  constructor
  · intro h
    constructor
    · intro idx0
      cases hadv : L.advance p.val (some (idx0.1, idx0.2.1)) with
      | none => change (sk idx0).val ≤ B + 1; omega
      | some dst0 =>
        have hdst := h (dst0.1, dst0.2, idx0.2.2)
        unfold pushSketch at hdst
        have hcarry : sk idx0 ≤ Finset.univ.sup (fun src : Fin n × Bool =>
            if L.advance p.val (some src) = some (dst0.1, dst0.2) then sk (src.1, src.2, idx0.2.2) else 0) := by
          have hmem := Finset.le_sup (f := fun src : Fin n × Bool =>
              if L.advance p.val (some src) = some (dst0.1, dst0.2) then sk (src.1, src.2, idx0.2.2) else 0)
            (Finset.mem_univ (idx0.1, idx0.2.1))
          simp only [hadv, ite_true] at hmem
          exact hmem
        exact hcarry.trans ((le_max_right _ _).trans hdst)
    · cases hent : L.enter 0 p.val with
      | none => change bCoin.val ≤ B + 1; omega
      | some dst0 =>
        have hdst := h (dst0.1, dst0.2, event)
        unfold pushSketch at hdst
        have hfresh : bCoin ≤ if (L.enter 0 p.val, event) = (some (dst0.1, dst0.2), event) then bCoin else 0 := by
          simp [hent]
        exact hfresh.trans ((le_max_left _ _).trans hdst)
  · rintro ⟨hsk, hcoin⟩ dst
    unfold pushSketch
    refine max_le ?_ ?_
    · by_cases hent : (L.enter 0 p.val, event) = (some (dst.1, dst.2.1), dst.2.2)
      · simp only [hent, ite_true]
        have h1 : L.enter 0 p.val = some (dst.1, dst.2.1) := congrArg Prod.fst hent
        have h2 : event = dst.2.2 := congrArg Prod.snd hent
        rw [h1] at hcoin
        simpa [h2] using hcoin
      · simp only [hent, ite_false]; exact Fin.zero_le _
    · refine Finset.sup_le fun src _ => ?_
      by_cases hadv : L.advance p.val (some src) = some (dst.1, dst.2.1)
      · simp only [hadv, ite_true]
        have hidx := hsk (src.1, src.2, dst.2.2)
        rw [hadv] at hidx
        exact hidx
      · simp only [hadv, ite_false]; exact Fin.zero_le _

private theorem push_product_maxGeom {P n B : ℕ} [NeZero P] (L : AgeLadder.Schedule P n) (p : Fin P)
    (xs : List Bool) (event : Bool) (sk' : SketchRegs n B) :
    (∑ sk : SketchRegs n B,
      sketchProductDist B (fun idx => (PowerLaw.entries L p 0 xs).count (some (idx.1, idx.2.1), idx.2.2)) sk *
        sketchStep L (p + 1) sk event sk') =
      sketchProductDist B
        (fun idx => (PowerLaw.entries L (p + 1) 0 (event :: xs)).count (some (idx.1, idx.2.1), idx.2.2)) sk' := by
  let cOld : SketchIdx n → ℕ :=
    fun idx => (PowerLaw.entries L p 0 xs).count (some (idx.1, idx.2.1), idx.2.2)
  let cNew : SketchIdx n → ℕ :=
    fun idx => (PowerLaw.entries L (p + 1) 0 (event :: xs)).count (some (idx.1, idx.2.1), idx.2.2)
  let lhs : SketchRegs n B → ℝ := fun sk' => ∑ sk : SketchRegs n B,
    sketchProductDist B cOld sk * sketchStep L (p + 1) sk event sk'
  let rhs : SketchRegs n B → ℝ := fun sk' => sketchProductDist B cNew sk'
  refine cdf_unique B lhs rhs ?_ sk'
  intro y
  have hlhs_cdf :
      (∑ x : SketchRegs n B, if ∀ idx, x idx ≤ y idx then lhs x else 0) =
      (∑ sk : SketchRegs n B, if ∀ idx0 : SketchIdx n,
        sk idx0 ≤ match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
          | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
          | some dst0 => y (dst0.1, dst0.2, idx0.2.2)
        then sketchProductDist B cOld sk else 0) *
      (∑ bCoin : Fin (B + 2),
        if bCoin ≤ match L.enter 0 (p + 1).val with
          | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
          | some dst0 => y (dst0.1, dst0.2, event)
        then maxGeomPMF B 1 bCoin else 0) := by
    dsimp only [lhs, sketchStep]
    have hstep1 :
        (∑ x : SketchRegs n B, if ∀ idx, x idx ≤ y idx then
          ∑ sk : SketchRegs n B, sketchProductDist B cOld sk *
            ∑ bCoin : Fin (B + 2), if pushSketch L (p + 1) sk event bCoin = x then maxGeomPMF B 1 bCoin else 0
        else 0) =
        ∑ sk : SketchRegs n B, sketchProductDist B cOld sk *
          ∑ bCoin : Fin (B + 2),
            (if ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst then maxGeomPMF B 1 bCoin else 0) := by
      have hswap : ∀ x : SketchRegs n B,
          (if ∀ idx, x idx ≤ y idx then
            ∑ sk : SketchRegs n B, sketchProductDist B cOld sk *
              ∑ bCoin : Fin (B + 2), if pushSketch L (p + 1) sk event bCoin = x then maxGeomPMF B 1 bCoin else 0
          else 0) =
          ∑ sk : SketchRegs n B, ∑ bCoin : Fin (B + 2),
            if (∀ idx, x idx ≤ y idx) ∧ pushSketch L (p + 1) sk event bCoin = x
            then sketchProductDist B cOld sk * maxGeomPMF B 1 bCoin else 0 := by
        intro x
        by_cases hx : ∀ idx, x idx ≤ y idx
        · rw [ite_true_eq hx]
          refine Finset.sum_congr rfl fun sk _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun bCoin _ => ?_
          by_cases hpb : pushSketch L (p + 1) sk event bCoin = x
          · rw [ite_true_eq hpb, ite_true_eq ⟨hx, hpb⟩]
          · have hna : ¬ ((∀ idx, x idx ≤ y idx) ∧ pushSketch L (p + 1) sk event bCoin = x) :=
              fun h => hpb h.2
            rw [ite_false_eq hpb, ite_false_eq hna, mul_zero]
        · rw [ite_false_eq hx]
          symm
          refine Finset.sum_eq_zero fun sk _ => Finset.sum_eq_zero fun bCoin _ => ?_
          have hna : ¬ ((∀ idx, x idx ≤ y idx) ∧ pushSketch L (p + 1) sk event bCoin = x) :=
            fun h => hx h.1
          rw [ite_false_eq hna]
      simp_rw [hswap]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun sk _ => ?_
      rw [Finset.sum_comm]
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun bCoin _ => ?_
      have huniq :
          (∑ x : SketchRegs n B,
            if (∀ idx, x idx ≤ y idx) ∧ pushSketch L (p + 1) sk event bCoin = x
            then sketchProductDist B cOld sk * maxGeomPMF B 1 bCoin else 0) =
          if ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst
          then sketchProductDist B cOld sk * maxGeomPMF B 1 bCoin else 0 := by
        have hinj : ∀ x : SketchRegs n B,
            (if (∀ idx, x idx ≤ y idx) ∧ pushSketch L (p + 1) sk event bCoin = x
             then sketchProductDist B cOld sk * maxGeomPMF B 1 bCoin else 0) =
            if x = pushSketch L (p + 1) sk event bCoin then
              (if ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst
               then sketchProductDist B cOld sk * maxGeomPMF B 1 bCoin else 0)
            else 0 := by
          intro x
          by_cases hx : x = pushSketch L (p + 1) sk event bCoin
          · subst hx
            have heq : pushSketch L (p + 1) sk event bCoin = pushSketch L (p + 1) sk event bCoin := rfl
            by_cases hd : ∀ idx, pushSketch L (p + 1) sk event bCoin idx ≤ y idx
            · rw [ite_true_eq ⟨hd, heq⟩, ite_true_eq heq, ite_true_eq hd]
            · have hna' : ¬ ((∀ idx, pushSketch L (p + 1) sk event bCoin idx ≤ y idx) ∧
                  pushSketch L (p + 1) sk event bCoin = pushSketch L (p + 1) sk event bCoin) :=
                fun h' => hd h'.1
              rw [ite_false_eq hna', ite_true_eq heq, ite_false_eq hd]
          · have hne : ¬ ((∀ idx, x idx ≤ y idx) ∧ pushSketch L (p + 1) sk event bCoin = x) :=
              fun h => hx h.2.symm
            rw [ite_false_eq hne, ite_false_eq hx]
        simp_rw [hinj, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      rw [huniq]
      by_cases hpush : ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst
      · rw [ite_true_eq hpush, ite_true_eq hpush]
      · rw [ite_false_eq hpush, ite_false_eq hpush, mul_zero]
    rw [hstep1]
    have hsplit_sk :
        (∑ sk : SketchRegs n B, sketchProductDist B cOld sk *
          ∑ bCoin : Fin (B + 2),
            if ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst then maxGeomPMF B 1 bCoin else 0) =
        ∑ sk : SketchRegs n B,
          (if ∀ idx0 : SketchIdx n,
            sk idx0 ≤ match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
              | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
              | some dst0 => y (dst0.1, dst0.2, idx0.2.2)
          then sketchProductDist B cOld sk else 0) *
          (∑ bCoin : Fin (B + 2),
            if bCoin ≤ match L.enter 0 (p + 1).val with
              | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
              | some dst0 => y (dst0.1, dst0.2, event)
            then maxGeomPMF B 1 bCoin else 0) := by
      refine Finset.sum_congr rfl fun sk _ => ?_
      by_cases hsk : ∀ idx0 : SketchIdx n,
          sk idx0 ≤ match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
            | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
            | some dst0 => y (dst0.1, dst0.2, idx0.2.2)
      · rw [ite_true_eq hsk, Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun bCoin _ => ?_
        have hiff := pushSketch_le_iff L (p + 1) sk event bCoin y
        by_cases hc : bCoin ≤ match L.enter 0 (p + 1).val with
            | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
            | some dst0 => y (dst0.1, dst0.2, event)
        · have hpush := hiff.mpr ⟨hsk, hc⟩
          rw [ite_true_eq hpush, ite_true_eq hc]
        · have hpush : ¬ ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst := fun hp =>
            hc (hiff.mp hp).2
          rw [ite_false_eq hpush, ite_false_eq hc, mul_zero]
      · rw [ite_false_eq hsk, zero_mul]
        have hz : ∀ bCoin : Fin (B + 2),
            (if ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst then maxGeomPMF B 1 bCoin else 0) = 0 := by
          intro bCoin
          have hnot : ¬ ∀ dst, pushSketch L (p + 1) sk event bCoin dst ≤ y dst := fun hp =>
            hsk (pushSketch_le_iff L (p + 1) sk event bCoin y |>.mp hp).1
          exact ite_false_eq hnot
        simp only [hz, Finset.sum_const_zero, mul_zero]
    rw [hsplit_sk, ← Finset.sum_mul]
  have hlhs_prod :
      (∑ x : SketchRegs n B, if ∀ idx : SketchIdx n, x idx ≤ y idx then lhs x else 0) =
      (∏ idx0 : SketchIdx n,
        (cdfBase B (match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
          | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
          | some dst0 => y (dst0.1, dst0.2, idx0.2.2))) ^ cOld idx0) *
      (cdfBase B (match L.enter 0 (p + 1).val with
        | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
        | some dst0 => y (dst0.1, dst0.2, event))) ^ 1 := by
    rw [hlhs_cdf, sketchProduct_cdf B cOld _, maxGeomPMF_cdf B 1 _]
  have hre_lhs :
      (∏ idx0 : SketchIdx n,
        (cdfBase B (match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
          | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
          | some dst0 => y (dst0.1, dst0.2, idx0.2.2))) ^ cOld idx0) =
      ∏ dst : SketchIdx n,
        (cdfBase B (y dst)) ^ (∑ src : Fin n × Bool,
          if L.advance (p + 1).val (some src) = some (dst.1, dst.2.1)
          then (PowerLaw.entries L p 0 xs).count (some src, dst.2.2) else 0) := by
    let destMap (idx0 : SketchIdx n) : Option (SketchIdx n) :=
      match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
      | none => none
      | some dst0 => some (dst0.1, dst0.2, idx0.2.2)
    have hfiber :
        (∏ idx0 : SketchIdx n,
          (cdfBase B (match L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
            | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
            | some dst0 => y (dst0.1, dst0.2, idx0.2.2))) ^ cOld idx0) =
        ∏ idx0 : SketchIdx n, ∏ dst : SketchIdx n,
          if destMap idx0 = some dst then (cdfBase B (y dst)) ^ cOld idx0 else 1 := by
      refine Finset.prod_congr rfl fun idx0 _ => ?_
      cases hadv : L.advance (p + 1).val (some (idx0.1, idx0.2.1)) with
      | none =>
        have hnone : ∀ dst : SketchIdx n, destMap idx0 ≠ some dst := by
          intro dst h
          simp [destMap, hadv] at h
        simp [cdfBase_top, hnone]
      | some dst0 =>
        let target : SketchIdx n := (dst0.1, dst0.2, idx0.2.2)
        have hdest : destMap idx0 = some target := by simp [destMap, hadv, target]
        have hif : ∀ dst : SketchIdx n,
            (if destMap idx0 = some dst then (cdfBase B (y dst)) ^ cOld idx0 else 1) =
            if dst = target then (cdfBase B (y target)) ^ cOld idx0 else 1 := by
          intro dst
          by_cases hdt : dst = target
          · subst hdt; simp [hdest]
          · have hne : destMap idx0 ≠ some dst := by simp [hdest, Option.some.injEq]; exact Ne.symm hdt
            simp [hdt, hne]
        rw [Finset.prod_congr rfl fun dst _ => hif dst]
        simp only [Finset.prod_ite_eq', Finset.mem_univ, ite_true]
        rfl
    rw [hfiber, Finset.prod_comm]
    refine Finset.prod_congr rfl fun dst _ => ?_
    have hpow_sum :
        (∏ idx0 : SketchIdx n,
          if destMap idx0 = some dst then (cdfBase B (y dst)) ^ cOld idx0 else 1) =
        (cdfBase B (y dst)) ^ (∑ idx0 : SketchIdx n,
          if destMap idx0 = some dst then cOld idx0 else 0) := by
      have hite : ∀ idx0 : SketchIdx n,
          (if destMap idx0 = some dst then (cdfBase B (y dst)) ^ cOld idx0 else (1 : ℝ)) =
          (cdfBase B (y dst)) ^ (if destMap idx0 = some dst then cOld idx0 else 0) := by
        intro idx0; split <;> simp
      simp_rw [hite, Finset.prod_pow_eq_pow_sum]
    rw [hpow_sum]
    congr 1
    rw [Fintype.sum_prod_type]
    have hinner_bool : ∀ (i0 : Fin n),
        (∑ p2 : Bool × Bool,
          if destMap (i0, p2) = some dst then cOld (i0, p2) else 0) =
        ∑ b2 : Bool,
          if L.advance (p + 1).val (some (i0, b2)) = some (dst.1, dst.2.1)
          then (PowerLaw.entries L p 0 xs).count (some (i0, b2), dst.2.2) else 0 := by
      intro i0
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun b1 _ => ?_
      rw [Fintype.sum_bool]
      have hadv_iff (b2 : Bool) : destMap (i0, b1, b2) = some dst ↔
          L.advance (p + 1).val (some (i0, b1)) = some (dst.1, dst.2.1) ∧ b2 = dst.2.2 := by
        dsimp only [destMap]
        cases hadv' : L.advance (p + 1).val (some (i0, b1)) with
        | none => simp
        | some dst0 =>
          rcases dst with ⟨d1, d21, d22⟩
          rcases dst0 with ⟨s1, s2⟩
          simp only [Option.some.injEq, Prod.mk.injEq]
          tauto
      cases hdst2 : dst.2.2
      · have hf : ¬ (true = false) := by decide
        by_cases hadv : L.advance (p + 1).val (some (i0, b1)) = some (dst.1, dst.2.1)
        · have ht : ¬ destMap (i0, b1, true) = some dst := fun h =>
            hf (((hadv_iff true).mp h).2.trans hdst2)
          have hff := (hadv_iff false).mpr ⟨hadv, hdst2.symm⟩
          rw [ite_false_eq ht, ite_true_eq hff, zero_add, ite_true_eq hadv]
        · have ht : ¬ destMap (i0, b1, true) = some dst := fun h => hadv ((hadv_iff true).mp h).1
          have hff : ¬ destMap (i0, b1, false) = some dst := fun h => hadv ((hadv_iff false).mp h).1
          rw [ite_false_eq ht, ite_false_eq hff, add_zero, ite_false_eq hadv]
      · have hf : ¬ (false = true) := by decide
        by_cases hadv : L.advance (p + 1).val (some (i0, b1)) = some (dst.1, dst.2.1)
        · have htt := (hadv_iff true).mpr ⟨hadv, hdst2.symm⟩
          have htf : ¬ destMap (i0, b1, false) = some dst := fun h =>
            hf (((hadv_iff false).mp h).2.trans hdst2)
          rw [ite_true_eq htt, ite_false_eq htf, add_zero, ite_true_eq hadv]
        · have htt : ¬ destMap (i0, b1, true) = some dst := fun h => hadv ((hadv_iff true).mp h).1
          have htf : ¬ destMap (i0, b1, false) = some dst := fun h => hadv ((hadv_iff false).mp h).1
          rw [ite_false_eq htt, ite_false_eq htf, add_zero, ite_false_eq hadv]
    simp_rw [hinner_bool]
    rw [Fintype.sum_prod_type (fun src : Fin n × Bool =>
      if L.advance (p + 1).val (some src) = some (dst.1, dst.2.1)
      then (PowerLaw.entries L p 0 xs).count (some src, dst.2.2) else 0)]
  have hre_coin :
      (cdfBase B (match L.enter 0 (p + 1).val with
        | none => ⟨B + 1, Nat.lt_succ_self (B + 1)⟩
        | some dst0 => y (dst0.1, dst0.2, event))) ^ 1 =
      ∏ dst : SketchIdx n,
        (cdfBase B (y dst)) ^ (if (L.enter 0 (p + 1).val, event) = (some (dst.1, dst.2.1), dst.2.2) then 1 else 0) := by
    cases hent : L.enter 0 (p + 1).val with
    | none => simp [cdfBase_top]
    | some dst0 =>
      let target : SketchIdx n := (dst0.1, dst0.2, event)
      symm
      refine (Finset.prod_eq_single target ?_ (fun h => False.elim (h (Finset.mem_univ target)))).trans ?_
      · intro dst _ hdt
        have hne : (some dst0, event) ≠ (some (dst.1, dst.2.1), dst.2.2) := by
          intro h
          apply hdt
          simp only [Prod.mk.injEq, Option.some.injEq] at h
          rcases h with ⟨h1, h2⟩
          exact Prod.ext (congrArg Prod.fst h1).symm (Prod.ext (congrArg Prod.snd h1).symm h2.symm)
        rw [ite_false_eq hne, pow_zero]
      · have hmatch : (some dst0, event) = (some (target.1, target.2.1), target.2.2) := rfl
        rw [ite_true_eq hmatch]
  rw [hlhs_prod, hre_lhs, hre_coin, ← Finset.prod_mul_distrib, sketchProduct_cdf B cNew y]
  refine Finset.prod_congr rfl fun dst _ => ?_
  rw [← pow_add]
  congr 1
  dsimp only [cNew]
  simp only [PowerLaw.entries, PowerLaw.bucket, PowerLaw.entries_tick, List.count_cons,
    beq_iff_eq, PowerLaw.transport_count (L.advance (p + 1).val) rfl, Nat.add_comm]

def plMaxGeomPeriodic {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (Nexact B H : ℕ) (hN : Nexact ≤ n) (a b : ℝ)
    (wDet : Fin n → ℝ) (wSk : Fin n → ℝ) :
    RandPeriodic P (Bool × PrefixRegs L Nexact × SketchRegs n B) Bool ℝ where
  init s :=
    let cInit : SketchIdx n → ℕ :=
      fun idx => (PowerLaw.entries L 0 0 (List.replicate H false)).count (some (idx.1, idx.2.1), idx.2.2)
    if s.1 = false ∧ s.2.1 = encodePrefix L Nexact hN (PowerLaw.entries L 0 0 (List.replicate H false))
    then sketchProductDist B cInit s.2.2 else 0
  init_nonneg s := by
    split
    · exact sketchProduct_nonneg B _ s.2.2
    · exact le_rfl
  init_sum := by
    let p0 := encodePrefix L Nexact hN (PowerLaw.entries L 0 0 (List.replicate H false))
    let cInit : SketchIdx n → ℕ :=
      fun idx => (PowerLaw.entries L 0 0 (List.replicate H false)).count (some (idx.1, idx.2.1), idx.2.2)
    change (∑ s : Bool × PrefixRegs L Nexact × SketchRegs n B,
      if s.1 = false ∧ s.2.1 = p0 then sketchProductDist B cInit s.2.2 else 0) = 1
    rw [Fintype.sum_prod_type]
    have hb : ∀ b0 : Bool,
        (∑ q : PrefixRegs L Nexact × SketchRegs n B,
          if b0 = false ∧ q.1 = p0 then sketchProductDist B cInit q.2 else 0) =
        if b0 = false then 1 else 0 := by
      intro b0
      by_cases hb0 : b0 = false
      · rw [Fintype.sum_prod_type]
        have hp : ∀ pr : PrefixRegs L Nexact,
            (∑ sk : SketchRegs n B,
              if b0 = false ∧ pr = p0 then sketchProductDist B cInit sk else 0) =
            if pr = p0 then 1 else 0 := by
          intro pr
          by_cases hpr : pr = p0
          · have hc1 : b0 = false ∧ pr = p0 := ⟨hb0, hpr⟩
            simp_rw [ite_true_eq hc1]
            rw [ite_true_eq hpr]
            exact sketchProduct_sum B cInit
          · have hna : ¬ (b0 = false ∧ pr = p0) := fun h => hpr h.2
            simp_rw [ite_false_eq hna]
            rw [ite_false_eq hpr, Finset.sum_const_zero]
        simp_rw [hp, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        rw [ite_true_eq hb0]
      · simp [hb0]
    simp_rw [hb, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  step p s u s' :=
    if s'.1 = u ∧ s'.2.1 = pushPrefix L Nexact hN (p + 1) s.2.1 s.1
    then sketchStep L (p + 1) s.2.2 s.1 s'.2.2 else 0
  step_nonneg p s u s' := by
    split
    · exact sketchStep_nonneg L (p + 1) s.2.2 s.1 s'.2.2
    · exact le_rfl
  step_sum p s u := by
    rw [Fintype.sum_prod_type]
    have hb : ∀ b' : Bool,
        (∑ q' : PrefixRegs L Nexact × SketchRegs n B,
          if b' = u ∧ q'.1 = pushPrefix L Nexact hN (p + 1) s.2.1 s.1
          then sketchStep L (p + 1) s.2.2 s.1 q'.2 else 0) =
        if b' = u then 1 else 0 := by
      intro b'
      by_cases hbu : b' = u
      · rw [Fintype.sum_prod_type]
        have hp : ∀ pr' : PrefixRegs L Nexact,
            (∑ sk' : SketchRegs n B,
              if b' = u ∧ pr' = pushPrefix L Nexact hN (p + 1) s.2.1 s.1
              then sketchStep L (p + 1) s.2.2 s.1 sk' else 0) =
            if pr' = pushPrefix L Nexact hN (p + 1) s.2.1 s.1 then 1 else 0 := by
          intro pr'
          by_cases hpr : pr' = pushPrefix L Nexact hN (p + 1) s.2.1 s.1
          · have hc1 : b' = u ∧ pr' = pushPrefix L Nexact hN (p + 1) s.2.1 s.1 := ⟨hbu, hpr⟩
            simp_rw [ite_true_eq hc1]
            rw [ite_true_eq hpr]
            exact sketchStep_sum L (p + 1) s.2.2 s.1
          · have hna : ¬ (b' = u ∧ pr' = pushPrefix L Nexact hN (p + 1) s.2.1 s.1) :=
              fun h => hpr h.2
            simp_rw [ite_false_eq hna]
            rw [ite_false_eq hpr, Finset.sum_const_zero]
        simp_rw [hp, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        rw [ite_true_eq hbu]
      · simp [hbu]
    simp_rw [hb, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  read _ s :=
    let prefVal : ℝ := ∑ i : Fin Nexact, ∑ sBit : Bool,
      wDet ⟨i.val, lt_of_lt_of_le i.isLt hN⟩ * ((s.2.1 i sBit s.1).val : ℝ)
    let skVal : ℝ := ∑ i : Fin n, if Nexact ≤ i.val then
      ∑ sBit : Bool, wSk i * geomEst (s.2.2 (i, sBit, s.1)) else 0
    PowerLaw.reflect s.1 (PowerLaw.middle a b - (prefVal + skVal))

private theorem runDist_plMaxGeom {P n : ℕ} [NeZero P] (L : AgeLadder.Schedule P n)
    (Nexact B H : ℕ) (hN : Nexact ≤ n) (a b : ℝ) (wDet wSk : Fin n → ℝ)
    (w : List Bool) (s : Bool × PrefixRegs L Nexact × SketchRegs n B) :
    let A := plMaxGeomPeriodic L Nexact B H hN a b wDet wSk
    let pCur := Checkpoint.phase P w.length
    let ents := PowerLaw.entries L pCur 0 (PowerLaw.older H w)
    runDist A (Checkpoint.phase P) 0 A.init w s =
      if s.1 = PowerLaw.newest w ∧ s.2.1 = encodePrefix L Nexact hN ents then
        sketchProductDist B (fun idx => ents.count (some (idx.1, idx.2.1), idx.2.2)) s.2.2
      else 0 := by
  induction w using List.reverseRecOn generalizing s with
  | nil =>
    have pz : Checkpoint.phase P 0 = 0 := by apply Fin.ext; simp [Checkpoint.phase]
    simp [runDist, plMaxGeomPeriodic, PowerLaw.newest, PowerLaw.older, PowerLaw.past, pz]
  | append_singleton w u ih =>
    let A := plMaxGeomPeriodic L Nexact B H hN a b wDet wSk
    change runDist A (Checkpoint.phase P) 0 A.init (w ++ [u]) s = _
    rw [runDist_append, runDist, runDist, advanceDist, Nat.zero_add]
    let pOld := Checkpoint.phase P w.length
    let hOld := PowerLaw.newest w
    let entsOld := PowerLaw.entries L pOld 0 (PowerLaw.older H w)
    let prefOld := encodePrefix L Nexact hN entsOld
    let cOld : SketchIdx n → ℕ := fun idx => entsOld.count (some (idx.1, idx.2.1), idx.2.2)
    have ih' : ∀ s0 : Bool × PrefixRegs L Nexact × SketchRegs n B,
        runDist A (Checkpoint.phase P) 0 A.init w s0 =
        if s0.1 = hOld ∧ s0.2.1 = prefOld then sketchProductDist B cOld s0.2.2 else 0 := ih
    simp_rw [ih']
    rw [Fintype.sum_prod_type]
    have hb : ∀ b0 : Bool,
        (∑ q0 : PrefixRegs L Nexact × SketchRegs n B,
          (if b0 = hOld ∧ q0.1 = prefOld then sketchProductDist B cOld q0.2 else 0) *
            A.step pOld (b0, q0) u s) =
        if b0 = hOld then
          if s.1 = u ∧ s.2.1 = pushPrefix L Nexact hN (pOld + 1) prefOld hOld then
            ∑ sk0 : SketchRegs n B, sketchProductDist B cOld sk0 * sketchStep L (pOld + 1) sk0 hOld s.2.2
          else 0
        else 0 := by
      intro b0
      by_cases hb0 : b0 = hOld
      · rw [Fintype.sum_prod_type]
        have hp : ∀ pr0 : PrefixRegs L Nexact,
            (∑ sk0 : SketchRegs n B,
              (if b0 = hOld ∧ pr0 = prefOld then sketchProductDist B cOld sk0 else 0) *
                A.step pOld (b0, pr0, sk0) u s) =
            if pr0 = prefOld then
              if s.1 = u ∧ s.2.1 = pushPrefix L Nexact hN (pOld + 1) prefOld hOld then
                ∑ sk0 : SketchRegs n B, sketchProductDist B cOld sk0 * sketchStep L (pOld + 1) sk0 hOld s.2.2
              else 0
            else 0 := by
          intro pr0
          by_cases hpr : pr0 = prefOld
          · simp only [A, plMaxGeomPeriodic]
            have hcond0 : b0 = hOld ∧ pr0 = prefOld := ⟨hb0, hpr⟩
            simp_rw [ite_true_eq hcond0, hb0, hpr]
            by_cases hcond : s.1 = u ∧ s.2.1 = pushPrefix L Nexact hN (pOld + 1) prefOld hOld
            · simp_rw [ite_true_eq hcond, ite_true]
            · simp_rw [ite_false_eq hcond, mul_zero, Finset.sum_const_zero, ite_true]
          · have hna : ¬ (b0 = hOld ∧ pr0 = prefOld) := fun h => hpr h.2
            simp_rw [ite_false_eq hna, zero_mul, Finset.sum_const_zero]
            rw [ite_false_eq hpr]
        simp_rw [hp, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        rw [ite_true_eq hb0]
      · simp [hb0]
    rw [Finset.sum_congr rfl fun b0 _ => hb b0, Finset.sum_ite_eq']
    simp only [Finset.mem_univ, ite_true]
    have hpush := pushPrefix_exact L Nexact hN pOld (PowerLaw.older H w) hOld
    have hprod := push_product_maxGeom L pOld (PowerLaw.older H w) hOld s.2.2
    have hpsuc : Checkpoint.phase P (w ++ [u]).length = pOld + 1 := by
      rw [List.length_append, List.length_singleton]
      exact PowerLaw.phase_succ P w.length
    have hold : PowerLaw.older H (w ++ [u]) = hOld :: PowerLaw.older H w := by
      simp [PowerLaw.older, PowerLaw.past_snoc, hOld]
    have hnew : PowerLaw.newest (w ++ [u]) = u := PowerLaw.newest_snoc w u
    rw [hpsuc, hold, hnew]
    rw [hpush, hprod]

/-! ### Weight, depth, failure sum, and bit bounds for power-law randomized upper bound -/

private theorem log_two_lt_one_real : Real.log 2 < 1 := by
  have hexp := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 3
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
    Nat.factorial_zero, Nat.cast_one, pow_zero, div_one, Nat.factorial_one, pow_one,
    Nat.factorial_two, Nat.cast_ofNat] at hexp
  have h2lt : (2 : ℝ) < Real.exp 1 := by linarith
  have hlog := Real.log_lt_log (by norm_num) h2lt
  simpa [Real.log_exp] using hlog

private theorem log2_plus_4_bound (H : ℕ) :
    H.log2 + 5 ≤ 2 ^ ((H.log2 + 4).log2 + 1) :=
  Nat.succ_le_of_lt Nat.lt_log2_self

private theorem depth_le_const_mul {r : ℝ} (hr : 1 < r) (H : ℕ) :
    let Dr := Nat.ceil (1 / Real.log r) + 1
    PowerLaw.depth r H ≤ Dr * ((H.log2 + 4).log2 + 1) := by
  intro Dr
  set E := (H.log2 + 4).log2 + 1
  have hpow : H.log2 + 5 ≤ 2 ^ E := log2_plus_4_bound H
  have hleN : H.log2 + 1 ≤ 2 ^ E := by omega
  have hleR : ((H.log2 + 1 : ℕ) : ℝ) ≤ ((2 ^ E : ℕ) : ℝ) := by exact_mod_cast hleN
  have hlr : 0 < Real.log r := Real.log_pos hr
  have hlog : Real.log ((H.log2 + 1 : ℕ) : ℝ) ≤ (E : ℝ) * Real.log 2 := by
    have h1 := Real.log_le_log (by positivity) hleR
    simpa [Real.log_pow] using h1
  have hlogE : Real.log ((H.log2 + 1 : ℕ) : ℝ) ≤ (E : ℝ) := by
    have h2 : (E : ℝ) * Real.log 2 ≤ (E : ℝ) := by
      simpa using mul_le_mul_of_nonneg_left log_two_lt_one_real.le (Nat.cast_nonneg E)
    linarith
  have hlogE' : Real.log ((H.log2 : ℝ) + 1) ≤ (E : ℝ) := by
    simpa only [Nat.cast_add, Nat.cast_one] using hlogE
  have hdiv : Real.log ((H.log2 : ℝ) + 1) / Real.log r ≤ ((Dr * E : ℕ) : ℝ) := by
    have hceil : 1 / Real.log r ≤ (Nat.ceil (1 / Real.log r) : ℝ) := Nat.le_ceil _
    have hDr : 1 / Real.log r ≤ (Dr : ℝ) := by dsimp [Dr]; push_cast; linarith
    have hrew : Real.log ((H.log2 : ℝ) + 1) / Real.log r =
        Real.log ((H.log2 : ℝ) + 1) * (1 / Real.log r) := by ring
    rw [hrew]
    push_cast
    calc
      Real.log ((H.log2 : ℝ) + 1) * (1 / Real.log r)
          ≤ (E : ℝ) * (Dr : ℝ) :=
            mul_le_mul hlogE' hDr (by positivity) (Nat.cast_nonneg E)
      _ = (Dr : ℝ) * (E : ℝ) := by ring
  unfold PowerLaw.depth
  exact Nat.ceil_le.mpr hdiv

private theorem shifted_uncapped_p {r : ℝ} (hr : 1 < r) (N H k : ℕ) (hk1 : 1 ≤ k)
    (hkd : k ≤ PowerLaw.depth r H) :
    let cap := H.log2 + 1
    let n := N + (PowerLaw.depth r H + 1)
    let L := PowerLaw.shifted hr cap N n
    (2 : ℝ) ^ (r ^ (k - 1)) ≤ (L.p (N + k) : ℝ) + 2 := by
  intro cap n L
  have hkm : k - 1 < PowerLaw.depth r H := by omega
  have hlt : ((k - 1 : ℕ) : ℝ) < Real.log (H.log2 + 1 : ℝ) / Real.log r := by
    by_contra! hle
    have hceil := Nat.ceil_le.mpr hle
    change PowerLaw.depth r H ≤ k - 1 at hceil
    omega
  have hlr : 0 < Real.log r := Real.log_pos hr
  have hmul : ((k - 1 : ℕ) : ℝ) * Real.log r < Real.log (H.log2 + 1 : ℝ) := (lt_div_iff₀ hlr).mp hlt
  have rpos : 0 < r := zero_lt_one.trans hr
  have hrpow_lt : r ^ (k - 1) < (H.log2 + 1 : ℝ) := by
    apply (Real.log_lt_log_iff (pow_pos rpos _) (by positivity)).mp
    rwa [Real.log_pow]
  have hexp_le : PowerLaw.exponentAt r (k - 1) ≤ cap := by
    unfold PowerLaw.exponentAt
    exact Nat.ceil_le.mpr (by exact_mod_cast hrpow_lt.le)
  have hw_eq : PowerLaw.meshWidth r cap (k - 1) = 2 ^ PowerLaw.exponentAt r (k - 1) := by
    unfold PowerLaw.meshWidth
    rw [min_eq_right hexp_le]
  have hp_ge : 2 ^ PowerLaw.exponentAt r (k - 1) ≤ L.p (N + k) := by
    have hk_eq : k = (k - 1) + 1 := by omega
    change 2 ^ PowerLaw.exponentAt r (k - 1) ≤ min (N + k) N + PowerLaw.meshStart r cap ((N + k) - N)
    rw [show (N + k) - N = (k - 1) + 1 by omega, PowerLaw.meshStart, Finset.sum_range_succ, ← hw_eq]
    omega
  have hpR : ((2 : ℝ) ^ PowerLaw.exponentAt r (k - 1)) ≤ (L.p (N + k) : ℝ) := by exact_mod_cast hp_ge
  have hceil_r : r ^ (k - 1) ≤ (PowerLaw.exponentAt r (k - 1) : ℝ) := Nat.le_ceil _
  have h2_le : (2 : ℝ) ^ (r ^ (k - 1)) ≤ (2 : ℝ) ^ (PowerLaw.exponentAt r (k - 1) : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) hceil_r
  rw [Real.rpow_natCast] at h2_le
  linarith

private theorem shifted_width_le_two_pow_B {r : ℝ} (hr : 1 < r) (H N : ℕ) (i : ℕ) :
    let cap := H.log2 + 1
    let B := H.log2 + 3
    let n := N + (PowerLaw.depth r H + 1)
    let L := PowerLaw.shifted hr cap N n
    2 * L.w i ≤ 2 ^ B := by
  intro cap B n L
  change 2 * (if i < N then 1 else PowerLaw.meshWidth r cap (i - N)) ≤ 2 ^ (H.log2 + 3)
  by_cases hi : i < N
  · simp only [hi, ite_true]
    have hpow := Nat.pow_le_pow_right (n := 2) (by decide) (show 1 ≤ H.log2 + 3 by omega)
    omega
  · simp only [hi, ite_false, PowerLaw.meshWidth]
    have hle : min cap (PowerLaw.exponentAt r (i - N)) ≤ cap := min_le_left _ _
    have hpow : 2 ^ min cap (PowerLaw.exponentAt r (i - N)) ≤ 2 ^ cap :=
      Nat.pow_le_pow_right (by decide) hle
    have hB : 2 * 2 ^ cap ≤ 2 ^ B := by
      have heq : 2 * 2 ^ cap = 2 ^ (H.log2 + 2) := by
        rw [← pow_succ']
      have hpow2 : 2 ^ (H.log2 + 2) ≤ 2 ^ B := Nat.pow_le_pow_right (by decide) (by dsimp [B]; omega)
      exact heq.le.trans hpow2
    exact (Nat.mul_le_mul_left 2 hpow).trans hB

private theorem prefix_regs_card {r : ℝ} (hr : 1 < r) (cap N n Nexact : ℕ) (_hN : Nexact ≤ n)
    (M : ℕ) (hMN : Nexact ≤ N + M) :
    let L := PowerLaw.shifted hr cap N n
    Fintype.card (PrefixRegs L Nexact) ≤
      2 ^ (8 * N + 4 * (∑ k ∈ Finset.range M, (Nat.ceil (r ^ k) + 2))) := by
  intro L
  have hcard : Fintype.card (PrefixRegs L Nexact) = ∏ i : Fin Nexact, (2 * L.w i.val + 1) ^ 4 := by
    simp [PrefixRegs]
    refine Finset.prod_congr rfl fun i _ => by ring
  rw [hcard]
  have hterm : ∀ i : Fin Nexact,
      (2 * L.w i.val + 1) ^ 4 ≤
      if i.val < N then 2 ^ 8
      else 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2)) := by
    intro i
    by_cases hi : i.val < N
    · simp only [hi, ite_true]
      have hw : L.w i.val = 1 := by simp [L, PowerLaw.shifted, hi]
      rw [hw]
      norm_num
    · simp only [hi, ite_false]
      have hw : L.w i.val = 2 ^ (min cap (PowerLaw.exponentAt r (i.val - N))) := by
        simp [L, PowerLaw.shifted, hi, PowerLaw.meshWidth]
      have hle : L.w i.val ≤ 2 ^ (Nat.ceil (r ^ (i.val - N))) := by
        rw [hw]
        exact Nat.pow_le_pow_right (by decide) (min_le_right _ _)
      have h21 : 2 * L.w i.val + 1 ≤ 2 ^ (Nat.ceil (r ^ (i.val - N)) + 2) := by
        have hpos : 1 ≤ 2 ^ Nat.ceil (r ^ (i.val - N)) := Nat.one_le_two_pow
        have hmul : 2 ^ (Nat.ceil (r ^ (i.val - N)) + 2) = 4 * 2 ^ Nat.ceil (r ^ (i.val - N)) := by
          rw [pow_add]; ring
        omega
      calc
        (2 * L.w i.val + 1) ^ 4 ≤ (2 ^ (Nat.ceil (r ^ (i.val - N)) + 2)) ^ 4 :=
          Nat.pow_le_pow_left h21 4
        _ = 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2)) := by rw [← pow_mul]; ring
  have hprod1 :
      (∏ i : Fin Nexact, (2 * L.w i.val + 1) ^ 4) ≤
      (∏ i : Fin Nexact, if i.val < N then (2 : ℕ) ^ 8 else 1) *
      (∏ i : Fin Nexact, if i.val < N then 1 else 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2))) := by
    rw [← Finset.prod_mul_distrib]
    refine Finset.prod_le_prod fun i _ => ?_
    by_cases hi : i.val < N
    · simpa [hi] using hterm i
    · simpa [hi] using hterm i
  have hpA : (∏ i : Fin Nexact, if i.val < N then (2 : ℕ) ^ 8 else 1) ≤ 2 ^ (8 * N) := by
    have hpow : (∏ i : Fin Nexact, if i.val < N then (2 : ℕ) ^ 8 else 1) =
        2 ^ (∑ i : Fin Nexact, if i.val < N then 8 else 0) := by
      have hrew : ∀ i : Fin Nexact,
          (if i.val < N then (2 : ℕ) ^ 8 else 1) = 2 ^ (if i.val < N then 8 else 0) := by
        intro i; split <;> simp
      simp_rw [hrew, Finset.prod_pow_eq_pow_sum]
    rw [hpow]
    refine Nat.pow_le_pow_right (by decide) ?_
    let Slt : Finset (Fin Nexact) := Finset.univ.filter (fun i => i.val < N)
    have hsum_card : (∑ i : Fin Nexact, if i.val < N then 8 else 0) = 8 * Slt.card := by
      rw [← Finset.sum_filter]
      change ∑ _i ∈ Slt, 8 = 8 * Slt.card
      simp [Finset.sum_const, smul_eq_mul, mul_comm]
    have hcard_le : Slt.card ≤ (Finset.range N).card := by
      refine Finset.card_le_card_of_injOn Fin.val ?_ ?_
      · intro i hi
        have hlt := (Finset.mem_filter.mp hi).2
        exact Finset.mem_range.mpr hlt
      · intro i1 _ i2 _ hEq
        exact Fin.ext hEq
    rw [Finset.card_range] at hcard_le
    nlinarith
  have hpB : (∏ i : Fin Nexact, if i.val < N then 1 else 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2))) ≤
      2 ^ (4 * (∑ k ∈ Finset.range M, (Nat.ceil (r ^ k) + 2))) := by
    have hpow : (∏ i : Fin Nexact, if i.val < N then (1 : ℕ) else 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2))) =
        2 ^ (4 * ∑ i : Fin Nexact, if i.val < N then 0 else Nat.ceil (r ^ (i.val - N)) + 2) := by
      have hrew : ∀ i : Fin Nexact,
          (if i.val < N then (1 : ℕ) else 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2))) =
          2 ^ (4 * if i.val < N then 0 else Nat.ceil (r ^ (i.val - N)) + 2) := by
        intro i; split <;> simp
      simp_rw [hrew, Finset.prod_pow_eq_pow_sum, ← Finset.mul_sum]
    rw [hpow]
    refine Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left 4 ?_)
    let Sge : Finset (Fin Nexact) := Finset.univ.filter (fun i => N ≤ i.val)
    have hsum_flt :
        (∑ i : Fin Nexact, if i.val < N then 0 else Nat.ceil (r ^ (i.val - N)) + 2) =
        ∑ i ∈ Sge, (Nat.ceil (r ^ (i.val - N)) + 2) := by
      have hite : ∀ i : Fin Nexact,
          (if i.val < N then 0 else Nat.ceil (r ^ (i.val - N)) + 2) =
          if N ≤ i.val then Nat.ceil (r ^ (i.val - N)) + 2 else 0 := by
        intro i
        by_cases hi : i.val < N
        · simp [hi, show ¬ N ≤ i.val by omega]
        · simp [hi, show N ≤ i.val by omega]
      simp_rw [hite]
      change ∑ i ∈ (Finset.univ : Finset (Fin Nexact)),
          (if N ≤ i.val then Nat.ceil (r ^ (i.val - N)) + 2 else 0) =
        ∑ i ∈ Sge, (Nat.ceil (r ^ (i.val - N)) + 2)
      rw [← Finset.sum_filter]
    rw [hsum_flt]
    have himg :
        (∑ i ∈ Sge, (Nat.ceil (r ^ (i.val - N)) + 2)) =
        ∑ k ∈ Sge.image (fun i : Fin Nexact => i.val - N), (Nat.ceil (r ^ k) + 2) := by
      symm
      refine Finset.sum_image ?_
      intro i1 hi1 i2 hi2 hEq
      have h1 : N ≤ i1.val := (Finset.mem_filter.mp hi1).2
      have h2 : N ≤ i2.val := (Finset.mem_filter.mp hi2).2
      dsimp only at hEq
      exact Fin.ext (by omega)
    rw [himg]
    refine Finset.sum_le_sum_of_subset ?_
    intro k hk
    obtain ⟨i, hi_mem, rfl⟩ := Finset.mem_image.mp hk
    have hiN : N ≤ i.val := (Finset.mem_filter.mp hi_mem).2
    have hi_lt : i.val < Nexact := i.isLt
    exact Finset.mem_range.mpr (by omega)
  calc
    (∏ i : Fin Nexact, (2 * L.w i.val + 1) ^ 4)
        ≤ (∏ i : Fin Nexact, if i.val < N then (2 : ℕ) ^ 8 else 1) *
          (∏ i : Fin Nexact, if i.val < N then 1 else 2 ^ (4 * (Nat.ceil (r ^ (i.val - N)) + 2))) := hprod1
    _ ≤ 2 ^ (8 * N) * 2 ^ (4 * ∑ k ∈ Finset.range M, (Nat.ceil (r ^ k) + 2)) := Nat.mul_le_mul hpA hpB
    _ = 2 ^ (8 * N + 4 * ∑ k ∈ Finset.range M, (Nat.ceil (r ^ k) + 2)) := by rw [← pow_add]

private theorem prefix_exp_linear {r : ℝ} (hr : 1 < r) (N N1 K S : ℕ) (hK : 1 ≤ K) :
    ∃ Cp : ℕ, ∀ Lη : ℕ,
      let m0 := Nat.ceil (Real.log ((K : ℝ) * ((Lη + S + 2 : ℕ) : ℝ)) / Real.log r) + 1
      8 * N + 4 * ∑ k ∈ Finset.range (N1 + m0), (Nat.ceil (r ^ k) + 2) ≤ Cp * (Lη + 1) := by
  have r0 : 0 < r := zero_lt_one.trans hr
  have hr1 : 0 < r - 1 := sub_pos.mpr hr
  let Cval : ℝ := (8 * (N : ℝ) + 12 * (N1 : ℝ) + 12 +
    (4 * r ^ (N1 + 2) / (r - 1) + 12 * r / (r - 1)) * (K : ℝ) * ((S + 2 : ℕ) : ℝ))
  refine ⟨Nat.ceil Cval + 1, fun Lη => ?_⟩
  intro m0
  have hm0_ge1 : 1 ≤ m0 := by dsimp [m0]; omega
  set X : ℝ := (K : ℝ) * ((Lη + S + 2 : ℕ) : ℝ)
  have hX1 : 1 ≤ X := by
    have hK1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    have hL2 : (2 : ℝ) ≤ ((Lη + S + 2 : ℕ) : ℝ) := by
      exact_mod_cast (show 2 ≤ Lη + S + 2 by omega)
    dsimp [X]
    nlinarith
  have hdepth := PowerLaw.pow_depth hr X hX1
  have hrm0 : r ^ (m0 - 1) ≤ r * X := by
    dsimp [m0, X]
    exact hdepth.2
  have hsum_R : ((8 * N + 4 * ∑ k ∈ Finset.range (N1 + m0), (Nat.ceil (r ^ k) + 2) : ℕ) : ℝ) ≤
      Cval * ((Lη + 1 : ℕ) : ℝ) := by
    have hceil_term : ∀ k : ℕ, ((Nat.ceil (r ^ k) + 2 : ℕ) : ℝ) ≤ r ^ k + 3 := by
      intro k
      have hlt := Nat.ceil_lt_add_one (pow_nonneg r0.le k)
      push_cast
      linarith
    have hgeom : (∑ k ∈ Finset.range (N1 + m0), r ^ k) ≤ r ^ (N1 + m0) / (r - 1) := by
      rw [le_div_iff₀ hr1, geom_sum_mul]
      linarith
    have hsplit_pow : r ^ (N1 + m0) = r ^ (N1 + 1) * r ^ (m0 - 1) := by
      rw [← pow_add]
      congr 1
      omega
    have hm0_ber : 1 + ((m0 - 1 : ℕ) : ℝ) * (r - 1) ≤ r ^ (m0 - 1) := by
      conv_rhs => rw [show r = 1 + (r - 1) by ring]
      exact bernoulli_real hr1.le (m0 - 1)
    have hm0_le : (m0 : ℝ) ≤ r ^ (m0 - 1) / (r - 1) + 1 := by
      have h1 : ((m0 - 1 : ℕ) : ℝ) * (r - 1) ≤ r ^ (m0 - 1) := by linarith
      have h2 : ((m0 - 1 : ℕ) : ℝ) ≤ r ^ (m0 - 1) / (r - 1) := (le_div_iff₀ hr1).mpr h1
      have h3 : (m0 : ℝ) = ((m0 - 1 : ℕ) : ℝ) + 1 := by exact_mod_cast (by omega : m0 = (m0 - 1) + 1)
      linarith
    have hX_le : X ≤ (K : ℝ) * ((S + 2 : ℕ) : ℝ) * ((Lη + 1 : ℕ) : ℝ) := by
      dsimp [X]
      have hL : ((Lη + S + 2 : ℕ) : ℝ) ≤ ((S + 2 : ℕ) : ℝ) * ((Lη + 1 : ℕ) : ℝ) := by
        have : Lη + S + 2 ≤ (S + 2) * (Lη + 1) := by nlinarith [Nat.zero_le Lη, Nat.zero_le S]
        exact_mod_cast this
      exact (mul_le_mul_of_nonneg_left hL (by positivity : (0 : ℝ) ≤ (K : ℝ))).trans_eq (by ring)
    have hL1 : (1 : ℝ) ≤ ((Lη + 1 : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ Lη + 1)
    have hmain : (∑ k ∈ Finset.range (N1 + m0), ((Nat.ceil (r ^ k) + 2 : ℕ) : ℝ)) ≤
        r ^ (N1 + m0) / (r - 1) + 3 * ((N1 : ℝ) + (m0 : ℝ)) := by
      calc
        ∑ k ∈ Finset.range (N1 + m0), ((Nat.ceil (r ^ k) + 2 : ℕ) : ℝ)
            ≤ ∑ k ∈ Finset.range (N1 + m0), (r ^ k + 3) :=
              Finset.sum_le_sum fun k _ => hceil_term k
        _ = (∑ k ∈ Finset.range (N1 + m0), r ^ k) + 3 * ((N1 + m0 : ℕ) : ℝ) := by
              rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_comm]
        _ ≤ r ^ (N1 + m0) / (r - 1) + 3 * ((N1 : ℝ) + (m0 : ℝ)) := by
              push_cast; linarith
    have hpow_le : r ^ (N1 + m0) / (r - 1) ≤ (r ^ (N1 + 2) / (r - 1)) * X := by
      rw [hsplit_pow]
      have h1 : r ^ (N1 + 1) * r ^ (m0 - 1) ≤ r ^ (N1 + 1) * (r * X) :=
        mul_le_mul_of_nonneg_left hrm0 (pow_nonneg r0.le _)
      have h2 : r ^ (N1 + 1) * (r * X) / (r - 1) = (r ^ (N1 + 2) / (r - 1)) * X := by
        rw [pow_succ]; ring
      exact (div_le_div_of_nonneg_right h1 hr1.le).trans_eq h2
    have hm0_le2 : 12 * (m0 : ℝ) ≤ 12 + (12 * r / (r - 1)) * X := by
      have h1 : (m0 : ℝ) ≤ (r * X) / (r - 1) + 1 := by
        have := div_le_div_of_nonneg_right hrm0 hr1.le
        linarith
      nlinarith [show 12 * ((r * X) / (r - 1)) = (12 * r / (r - 1)) * X by ring]
    have hcoeff1 : 0 ≤ 4 * r ^ (N1 + 2) / (r - 1) + 12 * r / (r - 1) := by positivity
    have hcoeff2 : 0 ≤ 8 * (N : ℝ) + 12 * (N1 : ℝ) + 12 := by positivity
    have hA : 8 * (N : ℝ) + 12 * (N1 : ℝ) + 12 ≤
        (8 * (N : ℝ) + 12 * (N1 : ℝ) + 12) * ((Lη + 1 : ℕ) : ℝ) := by
      simpa using mul_le_mul_of_nonneg_left hL1 hcoeff2
    have hB : (4 * r ^ (N1 + 2) / (r - 1) + 12 * r / (r - 1)) * X ≤
        (4 * r ^ (N1 + 2) / (r - 1) + 12 * r / (r - 1)) *
          ((K : ℝ) * ((S + 2 : ℕ) : ℝ) * ((Lη + 1 : ℕ) : ℝ)) :=
      mul_le_mul_of_nonneg_left hX_le hcoeff1
    have h4pow : 4 * (r ^ (N1 + m0) / (r - 1)) ≤ (4 * r ^ (N1 + 2) / (r - 1)) * X :=
      (mul_le_mul_of_nonneg_left hpow_le (by norm_num)).trans_eq (by ring)
    have hcast_lhs :
        ((8 * N + 4 * ∑ k ∈ Finset.range (N1 + m0), (Nat.ceil (r ^ k) + 2) : ℕ) : ℝ) =
        8 * (N : ℝ) + 4 * ∑ k ∈ Finset.range (N1 + m0), ((Nat.ceil (r ^ k) + 2 : ℕ) : ℝ) := by
      push_cast; ring
    rw [hcast_lhs]
    have hCval : Cval * ((Lη + 1 : ℕ) : ℝ) =
        (8 * (N : ℝ) + 12 * (N1 : ℝ) + 12) * ((Lη + 1 : ℕ) : ℝ) +
        (4 * r ^ (N1 + 2) / (r - 1) + 12 * r / (r - 1)) *
          ((K : ℝ) * ((S + 2 : ℕ) : ℝ) * ((Lη + 1 : ℕ) : ℝ)) := by
      dsimp [Cval]; ring
    rw [hCval]
    have hadd_comb : (4 * r ^ (N1 + 2) / (r - 1)) * X + (12 * r / (r - 1)) * X =
        (4 * r ^ (N1 + 2) / (r - 1) + 12 * r / (r - 1)) * X := by ring
    linarith
  have hC : Cval ≤ ((Nat.ceil Cval + 1 : ℕ) : ℝ) := by
    have := Nat.le_ceil Cval
    push_cast
    linarith
  have hR : ((8 * N + 4 * ∑ k ∈ Finset.range (N1 + m0), (Nat.ceil (r ^ k) + 2) : ℕ) : ℝ) ≤
      (((Nat.ceil Cval + 1) * (Lη + 1) : ℕ) : ℝ) := by
    have hmul := mul_le_mul_of_nonneg_right hC (by positivity : (0 : ℝ) ≤ ((Lη + 1 : ℕ) : ℝ))
    have hcast_rhs : (((Nat.ceil Cval + 1) * (Lη + 1) : ℕ) : ℝ) =
        ((Nat.ceil Cval + 1 : ℕ) : ℝ) * ((Lη + 1 : ℕ) : ℝ) := by push_cast; ring
    linarith
  exact_mod_cast hR

private theorem tail_fail_sum_bound {r γ : ℝ} (hr : 1 < r) (hγ : 0 < γ) :
    ∃ K S : ℕ, 1 ≤ K ∧ 1 ≤ S ∧ ∀ (N N1 H : ℕ) {η : ℝ}, 0 < η →
      let Lη := Nat.log2 (Nat.ceil (1 / η))
      let m0 := Nat.ceil (Real.log ((K : ℝ) * ((Lη + S + 2 : ℕ) : ℝ)) / Real.log r) + 1
      let cap := H.log2 + 1
      let n := N + (PowerLaw.depth r H + 1)
      let Nexact := min n (max N1 (N + m0))
      let L := PowerLaw.shifted hr cap N n
      ∑ i : Fin n, (if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0) ≤ η := by
  let q0 : ℝ := (2 : ℝ) ^ (-(γ / 3))
  have hq0_pos : 0 < q0 := by dsimp [q0]; positivity
  have hq0_lt1 : q0 < 1 := Real.rpow_lt_one_of_one_lt_of_neg (by norm_num) (by linarith)
  have hr1 : 0 < r - 1 := sub_pos.mpr hr
  let qstep : ℝ := q0 ^ (r - 1)
  have hqs_pos : 0 < qstep := Real.rpow_pos_of_pos hq0_pos _
  have hqs_lt1 : qstep < 1 := Real.rpow_lt_one hq0_pos.le hq0_lt1 hr1
  obtain ⟨K0, hK0⟩ := Filter.eventually_atTop.mp
    ((tendsto_pow_atTop_nhds_zero_of_lt_one hq0_pos.le hq0_lt1).eventually_lt_const (by norm_num : (0 : ℝ) < 1 / 2))
  let K := K0 + 1
  have hKq : q0 ^ K ≤ 1 / 2 := (hK0 K (by omega)).le
  let S := Nat.ceil (4 / (1 - qstep)) + 1
  have hS_pow : 4 / (1 - qstep) ≤ (2 : ℝ) ^ S := by
    have h1 : 4 / (1 - qstep) ≤ (S : ℝ) := by
      have := Nat.le_ceil (4 / (1 - qstep))
      dsimp [S]; push_cast; linarith
    have h2 : S < 2 ^ S := Nat.lt_two_pow_self
    have h2R : (S : ℝ) ≤ (2 : ℝ) ^ S := by exact_mod_cast h2.le
    linarith
  refine ⟨K, S, by omega, by omega, ?_⟩
  intro N N1 H η hη Lη m0 cap n Nexact L
  by_cases hfull : Nexact = n
  · have hzero : ∀ i : Fin n,
        (if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0) = 0 := by
      intro i
      have hi : ¬ Nexact ≤ i.val := by have := i.isLt; omega
      simp [hi]
    simp only [hzero, Finset.sum_const_zero]
    exact hη.le
  · have hNexact_lt : Nexact < n := lt_of_le_of_ne (min_le_left _ _) hfull
    have hNexact_eq : Nexact = max N1 (N + m0) := by
      dsimp [Nexact] at hNexact_lt ⊢
      exact min_eq_right (by omega)
    have hterm : ∀ i : Fin n,
        (if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0) ≤
        if N + m0 ≤ i.val then 4 * q0 ^ (r ^ (m0 - 1)) * qstep ^ (i.val - N - m0) else 0 := by
      intro i
      by_cases hi : Nexact ≤ i.val
      · have hiM : N + m0 ≤ i.val := by rw [hNexact_eq] at hi; exact le_trans (le_max_right _ _) hi
        have hk1 : 1 ≤ i.val - N := by omega
        have hkd : i.val - N ≤ PowerLaw.depth r H := by
          have := i.isLt
          dsimp [n] at this
          omega
        have hp := shifted_uncapped_p hr N H (i.val - N) hk1 hkd
        have hip : N + (i.val - N) = i.val := by omega
        rw [hip] at hp
        have hinv : (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) =
            4 * ((L.p i.val : ℝ) + 2) ^ (-(γ / 3)) := by
          rw [Real.rpow_neg (by positivity), div_eq_mul_inv]
        have hrpow1 : ((L.p i.val : ℝ) + 2) ^ (-(γ / 3)) ≤
            ((2 : ℝ) ^ (r ^ (i.val - N - 1))) ^ (-(γ / 3)) :=
          Real.rpow_le_rpow_of_nonpos (by positivity) hp (by linarith)
        have hbase : ((2 : ℝ) ^ (r ^ (i.val - N - 1))) ^ (-(γ / 3)) = q0 ^ (r ^ (i.val - N - 1)) := by
          dsimp [q0]
          rw [← Real.rpow_mul (by norm_num), mul_comm (r ^ (i.val - N - 1)), Real.rpow_mul (by norm_num)]
        have hj_eq : i.val - N - 1 = (m0 - 1) + (i.val - N - m0) := by omega
        set j := i.val - N - m0
        have hexp_ge : r ^ (m0 - 1) + (r - 1) * (j : ℝ) ≤ r ^ (i.val - N - 1) := by
          rw [hj_eq, pow_add]
          have h1r : 1 ≤ r ^ (m0 - 1) := one_le_pow₀ hr.le
          have hber : 1 + (j : ℝ) * (r - 1) ≤ r ^ j := by
            conv_rhs => rw [show r = 1 + (r - 1) by ring]
            exact bernoulli_real hr1.le j
          have hmul : r ^ (m0 - 1) * (1 + (j : ℝ) * (r - 1)) ≤ r ^ (m0 - 1) * r ^ j :=
            mul_le_mul_of_nonneg_left hber (by positivity)
          have hlin : (j : ℝ) * (r - 1) ≤ r ^ (m0 - 1) * ((j : ℝ) * (r - 1)) :=
            le_mul_of_one_le_left (by positivity) h1r
          nlinarith
        have hrpow2 : q0 ^ (r ^ (i.val - N - 1)) ≤ q0 ^ (r ^ (m0 - 1) + (r - 1) * (j : ℝ)) :=
          Real.rpow_le_rpow_of_exponent_ge hq0_pos hq0_lt1.le hexp_ge
        have hsplit_q : q0 ^ (r ^ (m0 - 1) + (r - 1) * (j : ℝ)) =
            q0 ^ (r ^ (m0 - 1)) * qstep ^ j := by
          rw [Real.rpow_add hq0_pos]
          congr 1
          dsimp [qstep]
          rw [← Real.rpow_natCast (q0 ^ (r - 1)) j, ← Real.rpow_mul hq0_pos.le]
        simp only [hi, hiM, ite_true]
        rw [hinv]
        have hcomb : ((L.p i.val : ℝ) + 2) ^ (-(γ / 3)) ≤ q0 ^ (r ^ (m0 - 1)) * qstep ^ j := by
          rw [← hbase] at hrpow2
          rw [← hsplit_q]
          exact hrpow1.trans hrpow2
        exact (mul_le_mul_of_nonneg_left hcomb (by norm_num : (0 : ℝ) ≤ 4)).trans_eq (by ring)
      · simp only [hi, ite_false]
        split
        · exact mul_nonneg (mul_nonneg (by norm_num) (Real.rpow_nonneg hq0_pos.le _)) (pow_nonneg hqs_pos.le _)
        · exact le_rfl
    have hsum_le :
        (∑ i : Fin n, if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0) ≤
        4 * q0 ^ (r ^ (m0 - 1)) * ∑ j ∈ Finset.range n, qstep ^ j := by
      let Sge : Finset (Fin n) := Finset.univ.filter (fun i => N + m0 ≤ i.val)
      have h1 :
          (∑ i : Fin n, if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0) ≤
          ∑ i : Fin n, (if N + m0 ≤ i.val then 4 * q0 ^ (r ^ (m0 - 1)) * qstep ^ (i.val - N - m0) else 0) :=
        Finset.sum_le_sum fun i _ => hterm i
      have h2 :
          (∑ i : Fin n, if N + m0 ≤ i.val then 4 * q0 ^ (r ^ (m0 - 1)) * qstep ^ (i.val - N - m0) else 0) =
          4 * q0 ^ (r ^ (m0 - 1)) * ∑ i ∈ Sge, qstep ^ (i.val - N - m0) := by
        rw [← Finset.sum_filter]
        change ∑ i ∈ Sge, (4 * q0 ^ (r ^ (m0 - 1)) * qstep ^ (i.val - N - m0)) = _
        rw [← Finset.mul_sum]
      have h3 : (∑ i ∈ Sge, qstep ^ (i.val - N - m0)) ≤ ∑ j ∈ Finset.range n, qstep ^ j := by
        have himg : (∑ i ∈ Sge, qstep ^ (i.val - N - m0)) =
            ∑ j ∈ Sge.image (fun i : Fin n => i.val - N - m0), qstep ^ j := by
          symm
          refine Finset.sum_image ?_
          intro i1 hi1 i2 hi2 hEq
          have h1' : N + m0 ≤ i1.val := (Finset.mem_filter.mp hi1).2
          have h2' : N + m0 ≤ i2.val := (Finset.mem_filter.mp hi2).2
          dsimp only at hEq
          exact Fin.ext (by omega)
        rw [himg]
        refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun j _ _ => pow_nonneg hqs_pos.le j)
        intro j hj
        obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hj
        have hi_lt : i.val < n := i.isLt
        exact Finset.mem_range.mpr (by omega)
      have hnonneg : 0 ≤ 4 * q0 ^ (r ^ (m0 - 1)) := mul_nonneg (by norm_num) (Real.rpow_nonneg hq0_pos.le _)
      exact h1.trans (h2.le.trans (mul_le_mul_of_nonneg_left h3 hnonneg))
    have hgeom : (∑ j ∈ Finset.range n, qstep ^ j) ≤ 1 / (1 - qstep) := by
      have h1q : 0 < 1 - qstep := sub_pos.mpr hqs_lt1
      rw [le_div_iff₀ h1q]
      have hg := geom_sum_mul qstep n
      have hnn : 0 ≤ qstep ^ n := pow_nonneg hqs_pos.le n
      linarith
    set X : ℝ := (K : ℝ) * ((Lη + S + 2 : ℕ) : ℝ)
    have hX1 : 1 ≤ X := by
      have hK1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast (show 1 ≤ K by omega)
      have hL2 : (2 : ℝ) ≤ ((Lη + S + 2 : ℕ) : ℝ) := by exact_mod_cast (show 2 ≤ Lη + S + 2 by omega)
      dsimp [X]
      nlinarith
    have hrm0 : X ≤ r ^ (m0 - 1) := by
      have hdepth := (PowerLaw.pow_depth hr X hX1).1
      dsimp [m0, X]
      exact hdepth
    have hq_exp : q0 ^ (r ^ (m0 - 1)) ≤ q0 ^ X :=
      Real.rpow_le_rpow_of_exponent_ge hq0_pos hq0_lt1.le hrm0
    have hq_pow : q0 ^ X = (q0 ^ K) ^ (Lη + S + 2) := by
      dsimp [X]
      rw [Real.rpow_mul hq0_pos.le, Real.rpow_natCast, Real.rpow_natCast]
    have hq_half : q0 ^ (r ^ (m0 - 1)) ≤ (1 / 2 : ℝ) ^ (Lη + S + 2) := by
      calc
        q0 ^ (r ^ (m0 - 1)) ≤ q0 ^ X := hq_exp
        _ = (q0 ^ K) ^ (Lη + S + 2) := hq_pow
        _ ≤ (1 / 2 : ℝ) ^ (Lη + S + 2) := pow_le_pow_left₀ (pow_nonneg hq0_pos.le K) hKq _
    have h4_bound :
        4 * q0 ^ (r ^ (m0 - 1)) * ∑ j ∈ Finset.range n, qstep ^ j ≤ (1 / 2 : ℝ) ^ (Lη + 2) := by
      have h1 : 4 * q0 ^ (r ^ (m0 - 1)) * ∑ j ∈ Finset.range n, qstep ^ j ≤
          q0 ^ (r ^ (m0 - 1)) * (4 / (1 - qstep)) := by
        have hnonneg : 0 ≤ 4 * q0 ^ (r ^ (m0 - 1)) := mul_nonneg (by norm_num) (Real.rpow_nonneg hq0_pos.le _)
        calc
          4 * q0 ^ (r ^ (m0 - 1)) * ∑ j ∈ Finset.range n, qstep ^ j
              ≤ 4 * q0 ^ (r ^ (m0 - 1)) * (1 / (1 - qstep)) :=
                mul_le_mul_of_nonneg_left hgeom hnonneg
          _ = q0 ^ (r ^ (m0 - 1)) * (4 / (1 - qstep)) := by ring
      have h2 : q0 ^ (r ^ (m0 - 1)) * (4 / (1 - qstep)) ≤
          (1 / 2 : ℝ) ^ (Lη + S + 2) * (2 : ℝ) ^ S :=
        mul_le_mul hq_half hS_pow (by positivity) (by positivity)
      have h3 : (1 / 2 : ℝ) ^ (Lη + S + 2) * (2 : ℝ) ^ S = (1 / 2 : ℝ) ^ (Lη + 2) := by
        rw [show Lη + S + 2 = (Lη + 2) + S by omega, pow_add, mul_assoc, ← mul_pow]
        norm_num
      exact h1.trans (h2.trans_eq h3)
    have hhalf_eta : (1 / 2 : ℝ) ^ (Lη + 2) ≤ η := by
      have hc_lt : Nat.ceil (1 / η) < 2 ^ (Lη + 1) := by
        dsimp [Lη]
        exact Nat.lt_log2_self
      have hle_nat : Nat.ceil (1 / η) ≤ 2 ^ (Lη + 2) :=
        hc_lt.le.trans (Nat.pow_le_pow_right (by decide) (by omega))
      have hle_real : 1 / η ≤ (2 : ℝ) ^ (Lη + 2) :=
        (Nat.le_ceil (1 / η)).trans (by exact_mod_cast hle_nat)
      have h1_eta : (1 : ℝ) ≤ η * (2 : ℝ) ^ (Lη + 2) := by
        simpa [mul_comm] using (div_le_iff₀ hη).mp hle_real
      rw [div_pow, one_pow, div_le_iff₀ (by positivity)]
      exact h1_eta
    exact hsum_le.trans (h4_bound.trans hhalf_eta)

private theorem sketchProduct_marginal {n : ℕ} (B : ℕ) (counts : SketchIdx n → ℕ)
    (idx0 : SketchIdx n) (P : Fin (B + 2) → Prop) [DecidablePred P] :
    (∑ sk : SketchRegs n B, if P (sk idx0) then sketchProductDist B counts sk else 0) =
      ∑ k : Fin (B + 2), if P k then maxGeomPMF B (counts idx0) k else 0 := by
  let f : SketchIdx n → Fin (B + 2) → ℝ := fun idx k =>
    if idx = idx0 then (if P k then maxGeomPMF B (counts idx) k else 0)
    else maxGeomPMF B (counts idx) k
  have hrew : ∀ sk : SketchRegs n B,
      (if P (sk idx0) then sketchProductDist B counts sk else 0) = ∏ idx : SketchIdx n, f idx (sk idx) := by
    intro sk
    by_cases hP : P (sk idx0)
    · rw [ite_true_eq hP]
      unfold sketchProductDist
      refine Finset.prod_congr rfl fun idx _ => ?_
      by_cases hidx : idx = idx0
      · subst hidx
        simp only [f, ite_true]
        rw [ite_true_eq hP]
      · simp only [f, hidx, ite_false]
    · rw [ite_false_eq hP]
      symm
      refine Finset.prod_eq_zero (Finset.mem_univ idx0) ?_
      simp only [f, ite_true]
      exact ite_false_eq hP
  simp_rw [hrew]
  rw [← Fintype.prod_sum f]
  have hzero : (∏ idx : SketchIdx n, ∑ k : Fin (B + 2), f idx k) = ∑ k : Fin (B + 2), f idx0 k := by
    refine Finset.prod_eq_single idx0 ?_ (fun h => False.elim (h (Finset.mem_univ idx0)))
    intro idx _ hne
    have hcol : ∀ k : Fin (B + 2), f idx k = maxGeomPMF B (counts idx) k := fun k => by
      simp only [f, hne, ite_false]
    simp_rw [hcol]
    exact maxGeomPMF_sum B (counts idx)
  rw [hzero]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [f, ite_true]

private theorem meshStart_ge_self {r : ℝ} (hr : 1 < r) (cap : ℕ) :
    ∀ k : ℕ, k ≤ PowerLaw.meshStart r cap k
  | 0 => Nat.zero_le _
  | k + 1 => by
    have ih := meshStart_ge_self hr cap k
    rw [PowerLaw.meshStart] at ih ⊢
    rw [Finset.sum_range_succ]
    have hw : 1 ≤ PowerLaw.meshWidth r cap k := by
      unfold PowerLaw.meshWidth
      exact Nat.one_le_two_pow
    omega

theorem powerlaw_randomized_clocked_upper {a b : ℝ} (ha : 2 ≤ a) (hab : a < b) :
    ∃ C : ℕ, ∀ (H : ℕ) (δ η : ℝ), PowerLaw.tail b H ≤ δ → 0 < η → η ≤ 1 →
      ∃ (S : Type) (_ : Fintype S) (A : RandClocked S Bool ℝ),
        RandSafe A id (PowerLaw.Accurate a b δ) η ∧
        Fintype.card S ≤
          2 ^ (C * (Nat.log2 (Nat.ceil (1 / η)) + (Nat.log2 (H.log2 + 4) + 1) ^ 2)) := by
  have a0 : 0 < a := by linarith
  have b0 : 0 < b := by linarith
  obtain ⟨r, hr, hrmesh⟩ := exists_between ((one_lt_div (by linarith : 0 < a + 1)).mpr (by linarith : a + 1 < b + 1))
  have hgap := (lt_div_iff₀ (by linarith : 0 < a + 1)).mp hrmesh
  let γ : ℝ := (b + 1) - r * (a + 1)
  have hγ : 0 < γ := by dsimp [γ]; linarith
  obtain ⟨N, hassemble⟩ := PowerLaw.power_weights ha hab hr hrmesh
  obtain ⟨N1p, hN1p⟩ := PowerLaw.eventual_power_payment (X := b) (Y := a * 8 ^ (-a - 1))
    (show -b - 1 + 2 * γ / 3 < r * (-a - 1) by dsimp [γ]; linarith) (by positivity)
  let N1 := max N N1p
  obtain ⟨K, S_tail, hK, hStail, htailBound⟩ := tail_fail_sum_bound hr hγ
  obtain ⟨Cp, hCp⟩ := prefix_exp_linear hr N N1 K S_tail hK
  let Dr := Nat.ceil (1 / Real.log r) + 1
  refine ⟨1 + Cp + 4 * (N + Dr + 1), fun H δ η hd hη _ => ?_⟩
  let cap := H.log2 + 1
  let P := 2 ^ cap
  let B := H.log2 + 3
  let n := N + (PowerLaw.depth r H + 1)
  let L := PowerLaw.shifted hr cap N n
  let Lη := Nat.log2 (Nat.ceil (1 / η))
  let m0 := Nat.ceil (Real.log ((K : ℝ) * ((Lη + S_tail + 2 : ℕ) : ℝ)) / Real.log r) + 1
  let Nexact := min n (max N1 (N + m0))
  have hN : Nexact ≤ n := min_le_left _ _
  have : NeZero P := ⟨(Nat.two_pow_pos _).ne'⟩
  obtain ⟨wDet, hwDet⟩ := hassemble cap n
  let lam (i : Fin n) : ℝ := ((L.p i.val : ℝ) + 2) ^ (γ / 3)
  let wSk (i : Fin n) : ℝ := b * ((L.p i.val : ℝ) + 2) ^ (-b - 1 + γ / 3)
  let wLo (i : Fin n) : ℝ := if i.val < Nexact then wDet i else wSk i / lam i
  let wHi (i : Fin n) : ℝ := if i.val < Nexact then wDet i else wSk i * lam i
  have hlam_ge1 : ∀ i : Fin n, 1 ≤ lam i := fun i =>
    have hp0 : (0 : ℝ) ≤ (L.p i.val : ℝ) := Nat.cast_nonneg _
    Real.one_le_rpow (by linarith) (by positivity)
  have hwSk_nonneg : ∀ i : Fin n, 0 ≤ wSk i := fun i => by dsimp [wSk]; positivity
  have hw_ord : ∀ i : Fin n, wLo i ≤ wHi i := by
    intro i
    by_cases hi : i.val < Nexact
    · simp [wLo, wHi, hi]
    · simp only [wLo, wHi, hi, ite_false]
      have h1 := div_le_self (hwSk_nonneg i) (hlam_ge1 i)
      have h2 := le_mul_of_one_le_right (hwSk_nonneg i) (hlam_ge1 i)
      exact h1.trans h2
  have hlocal : ∀ (p : Fin P) (j : ℕ) (i : Fin n) (s : Bool),
      PowerLaw.bucket L j p = some (i, s) →
      (PowerLaw.powerWeight b (j + 1) ≤ wLo i ∧ wLo i ≤ PowerLaw.powerWeight a (j + 1)) ∧
      (PowerLaw.powerWeight b (j + 1) ≤ wHi i ∧ wHi i ≤ PowerLaw.powerWeight a (j + 1)) := by
    intro p j i s heq
    have spec := PowerLaw.bucket_spec L p j
    rw [heq] at spec
    by_cases hi : i.val < Nexact
    · have hw := hwDet i j spec.1 spec.2.1 spec.2.2
      simp only [wLo, wHi, hi, ite_true]
      exact ⟨hw, hw⟩
    · have hi_ge : Nexact ≤ i.val := not_lt.mp hi
      have hi_lt : i.val < n := i.isLt
      have hNexact_eq : Nexact = max N1 (N + m0) := by
        dsimp [Nexact]; exact min_eq_right (by omega)
      have hiN1 : N1 ≤ i.val := by rw [hNexact_eq] at hi_ge; exact (le_max_left _ _).trans hi_ge
      have hiN : N ≤ i.val := (le_max_left _ _).trans hiN1
      have hiN1p : N1p ≤ i.val := (le_max_right _ _).trans hiN1
      have hpi : i.val ≤ L.p i.val := by
        have hm := meshStart_ge_self hr cap (i.val - N)
        change i.val ≤ min i.val N + PowerLaw.meshStart r cap (i.val - N)
        omega
      have hp_pos : (0 : ℝ) < (L.p i.val : ℝ) + 2 := by positivity
      have hwLo_eq : wLo i = b * ((L.p i.val : ℝ) + 2) ^ (-b - 1) := by
        simp only [wLo, hi, ite_false, wSk, lam]
        rw [div_eq_mul_inv, ← Real.rpow_neg hp_pos.le, mul_assoc, ← Real.rpow_add hp_pos]
        congr 2
        ring
      have hwHi_eq : wHi i = b * ((L.p i.val : ℝ) + 2) ^ (-b - 1 + 2 * γ / 3) := by
        simp only [wHi, hi, ite_false, wSk, lam]
        rw [mul_assoc, ← Real.rpow_add hp_pos]
        congr 2
        ring
      have hlb : PowerLaw.powerWeight b (j + 1) ≤ wLo i := by
        rw [hwLo_eq]
        refine (PowerLaw.weight_bounds b0 (j + 1)).2.trans ?_
        refine mul_le_mul_of_nonneg_left ?_ b0.le
        exact Real.rpow_le_rpow_of_nonpos hp_pos (by exact_mod_cast (show L.p i.val + 2 ≤ j + 1 + 1 by exact Nat.add_le_add_right spec.1 2)) (by linarith)
      have hub : wHi i ≤ PowerLaw.powerWeight a (j + 1) := by
        rw [hwHi_eq]
        refine (hN1p (L.p i.val) (by omega)).trans ?_
        let x := PowerLaw.meshStart r cap (i.val - N)
        have eqp : L.p i = N + x := by simp [L, PowerLaw.shifted, min_eq_right hiN, x]
        have eqw : L.w i = PowerLaw.meshWidth r cap (i.val - N) := by
          simp [L, PowerLaw.shifted, not_lt.mpr hiN]
        have env := PowerLaw.mesh_envelope hr cap (i.val - N)
        change (x : ℝ) + 2 * PowerLaw.meshWidth r cap (i.val - N) + 3 ≤ 8 * ((x : ℝ) + 2) ^ r at env
        have xx : (x : ℝ) ≤ L.p i := by rw [eqp]; push_cast; linarith
        have add (u v : ℝ) (u1 : 1 ≤ u) (uv : u ≤ v) : u ^ r + (v - u) ≤ v ^ r := by
          have u0 := zero_lt_one.trans_le u1
          have v0 := u0.trans_le uv
          have up := Real.rpow_le_rpow u0.le uv (sub_nonneg.mpr hr.le)
          have one := Real.one_le_rpow u1 (sub_nonneg.mpr hr.le)
          have fact (z : ℝ) (z0 : 0 < z) : z ^ r = z ^ (r - 1) * z := by
            rw [← Real.rpow_add_one z0.ne', sub_add_cancel]
          rw [fact _ u0, fact _ v0]
          nlinarith [mul_nonneg (sub_nonneg.mpr one) (sub_nonneg.mpr uv),
            mul_le_mul_of_nonneg_right up v0.le]
        have diff := add ((x : ℝ) + 2) ((L.p i : ℝ) + 2) (by linarith) (by linarith)
        have dj : (j : ℝ) < (L.p i : ℝ) + 2 * PowerLaw.meshWidth r cap (i.val - N) := by
          rw [← eqw]; exact_mod_cast spec.2.1
        rw [Nat.add_comm j 1]
        exact PowerLaw.slow_envelope a0 hr (by linarith)
      have hlo_ub : wLo i ≤ PowerLaw.powerWeight a (j + 1) := (hw_ord i).trans hub
      have hhi_lb : PowerLaw.powerWeight b (j + 1) ≤ wHi i := hlb.trans (hw_ord i)
      exact ⟨⟨hlb, hlo_ub⟩, ⟨hhi_lb, hub⟩⟩
  have hcutoff : H ≤ L.p n := by
    have h := PowerLaw.mesh_cutoff hr H cap (P := P) (Nat.two_pow_pos _) le_rfl
    have small : H < P := Nat.lt_log2_self
    simp only [Nat.div_eq_of_lt small, Nat.zero_add] at h
    change H ≤ min n N + PowerLaw.meshStart r cap (n - N)
    simpa [n] using h.trans (Nat.le_add_left _ (min n N))
  let M := plMaxGeomPeriodic L Nexact B H hN a b wDet wSk
  let A := randPeriodic_to_clocked M
  refine ⟨Bool × PrefixRegs L Nexact × SketchRegs n B, inferInstance, A, ?_, ?_⟩
  · intro w
    rw [failProb_periodic_to_clocked]
    unfold failProb
    let pCur := Checkpoint.phase P w.length
    let h := PowerLaw.newest w
    let ents := PowerLaw.entries L pCur 0 (PowerLaw.older H w)
    let pref := encodePrefix L Nexact hN ents
    let cAll : SketchIdx n → ℕ := fun idx => ents.count (some (idx.1, idx.2.1), idx.2.2)
    have hrun : ∀ s : Bool × PrefixRegs L Nexact × SketchRegs n B,
        runDist M (Checkpoint.phase P) 0 M.init w s =
        if s.1 = h ∧ s.2.1 = pref then sketchProductDist B cAll s.2.2 else 0 := fun s =>
      runDist_plMaxGeom L Nexact B H hN a b wDet wSk w s
    have hreduce :
        (∑ s : Bool × PrefixRegs L Nexact × SketchRegs n B,
          if PowerLaw.Accurate a b δ w (M.read pCur s) then 0 else runDist M (Checkpoint.phase P) 0 M.init w s) =
        ∑ sk : SketchRegs n B,
          if PowerLaw.Accurate a b δ w (M.read pCur (h, pref, sk)) then 0 else sketchProductDist B cAll sk := by
      simp_rw [hrun]
      rw [Fintype.sum_prod_type]
      have hb_sum : ∀ bVal : Bool,
          (∑ q : PrefixRegs L Nexact × SketchRegs n B,
            if PowerLaw.Accurate a b δ w (M.read pCur (bVal, q)) then 0
            else if bVal = h ∧ q.1 = pref then sketchProductDist B cAll q.2 else 0) =
          if bVal = h then
            ∑ sk : SketchRegs n B,
              if PowerLaw.Accurate a b δ w (M.read pCur (h, pref, sk)) then 0 else sketchProductDist B cAll sk
          else 0 := by
        intro bVal
        by_cases hbVal : bVal = h
        · rw [Fintype.sum_prod_type]
          have hp_sum : ∀ pr : PrefixRegs L Nexact,
              (∑ sk : SketchRegs n B,
                if PowerLaw.Accurate a b δ w (M.read pCur (bVal, pr, sk)) then 0
                else if bVal = h ∧ pr = pref then sketchProductDist B cAll sk else 0) =
              if pr = pref then
                ∑ sk : SketchRegs n B,
                  if PowerLaw.Accurate a b δ w (M.read pCur (h, pref, sk)) then 0 else sketchProductDist B cAll sk
              else 0 := by
            intro pr
            by_cases hpr : pr = pref
            · have hc1 : bVal = h ∧ pr = pref := ⟨hbVal, hpr⟩
              simp_rw [ite_true_eq hc1, hbVal, hpr, ite_true]
            · have hna : ¬ (bVal = h ∧ pr = pref) := fun h' => hpr h'.2
              simp_rw [ite_false_eq hna, ite_self]
              rw [ite_false_eq hpr, Finset.sum_const_zero]
          simp_rw [hp_sum, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
          rw [ite_true_eq hbVal]
        · have hna : ∀ q : PrefixRegs L Nexact × SketchRegs n B, ¬ (bVal = h ∧ q.1 = pref) :=
            fun q h' => hbVal h'.1
          have hq : ∀ q : PrefixRegs L Nexact × SketchRegs n B,
              (if bVal = h ∧ q.1 = pref then sketchProductDist B cAll q.2 else 0) = 0 :=
            fun q => ite_false_eq (hna q)
          simp_rw [hq, ite_self, Finset.sum_const_zero]
          rw [ite_false_eq hbVal]
      simp_rw [hb_sum, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    rw [hreduce]
    let Good (sk : SketchRegs n B) : Prop :=
      ∀ i : Fin n, Nexact ≤ i.val → ∀ sBit : Bool,
        let c := cAll (i, sBit, h)
        let g := geomEst (sk (i, sBit, h))
        (c : ℝ) / lam i ≤ g ∧ g ≤ (c : ℝ) * lam i
    have hsplit_sum (f : Fin n → Bool → ℝ) :
        (∑ i : Fin n, ∑ sBit : Bool, f i sBit) =
        (∑ i : Fin Nexact, ∑ sBit : Bool, f ⟨i.val, lt_of_lt_of_le i.isLt hN⟩ sBit) +
        (∑ i : Fin n, if Nexact ≤ i.val then ∑ sBit : Bool, f i sBit else 0) := by
      have h1 :
          (∑ i : Fin n, ∑ sBit : Bool, f i sBit) =
          (∑ i : Fin n, if i.val < Nexact then ∑ sBit : Bool, f i sBit else 0) +
          (∑ i : Fin n, if Nexact ≤ i.val then ∑ sBit : Bool, f i sBit else 0) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        by_cases hi : i.val < Nexact
        · simp [hi, show ¬ Nexact ≤ i.val by omega]
        · simp [hi, show Nexact ≤ i.val by omega]
      rw [h1]
      congr 1
      rw [← Finset.sum_filter]
      symm
      refine Finset.sum_bij (fun i _ => (⟨i.val, lt_of_lt_of_le i.isLt hN⟩ : Fin n)) ?_ ?_ ?_ ?_
      · intro i _; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩
      · intro i1 _ i2 _ hEq; exact Fin.ext (congrArg (Fin.val : Fin n → ℕ) hEq)
      · intro i hi
        have hilt := (Finset.mem_filter.mp hi).2
        exact ⟨⟨i.val, hilt⟩, Finset.mem_univ _, Fin.ext rfl⟩
      · intro _ _; rfl
    have hgood_ok : ∀ sk : SketchRegs n B, Good sk →
        PowerLaw.Accurate a b δ w (M.read pCur (h, pref, sk)) := by
      intro sk hgood
      change PowerLaw.Accurate a b δ w (PowerLaw.reflect h (PowerLaw.middle a b - _))
      rw [PowerLaw.correction_iff ha hab.le]
      let prefVal : ℝ := ∑ i : Fin Nexact, ∑ sBit : Bool,
        wDet ⟨i.val, lt_of_lt_of_le i.isLt hN⟩ * ((pref i sBit h).val : ℝ)
      let skVal : ℝ := ∑ i : Fin n, if Nexact ≤ i.val then
        ∑ sBit : Bool, wSk i * geomEst (sk (i, sBit, h)) else 0
      let vLo := ((ents.map (PowerLaw.valueAtom wLo h)).sum)
      let vHi := ((ents.map (PowerLaw.valueAtom wHi h)).sum)
      have hvLo_eq : vLo = ∑ j : Fin n × Bool, wLo j.1 * (ents.count (some j, h) : ℝ) :=
        (PowerLaw.eval_counts wLo h ents).symm
      have hvHi_eq : vHi = ∑ j : Fin n × Bool, wHi j.1 * (ents.count (some j, h) : ℝ) :=
        (PowerLaw.eval_counts wHi h ents).symm
      have hlo_le : vLo ≤ prefVal + skVal := by
        rw [hvLo_eq, Fintype.sum_prod_type, hsplit_sum (fun i sBit => wLo i * (ents.count (some (i, sBit), h) : ℝ))]
        refine add_le_add ?_ ?_
        · refine le_of_eq (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun sBit _ => ?_)
          have hi : (⟨i.val, lt_of_lt_of_le i.isLt hN⟩ : Fin n).val < Nexact := i.isLt
          have hcnt : (pref i sBit h).val = ents.count (some (⟨i.val, lt_of_lt_of_le i.isLt hN⟩, sBit), h) :=
            prefix_counts_val L Nexact hN pCur 0 (PowerLaw.older H w) i sBit h
          simp [wLo, hi, hcnt]
        · refine Finset.sum_le_sum fun i _ => ?_
          by_cases hi : Nexact ≤ i.val
          · have hni : ¬ i.val < Nexact := not_lt.mpr hi
            simp only [hi, ite_true]
            refine Finset.sum_le_sum fun sBit _ => ?_
            have hg := (hgood i hi sBit).1
            have hmul := mul_le_mul_of_nonneg_left hg (hwSk_nonneg i)
            simpa [wLo, hni, div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using hmul
          · simp [hi]
      have hle_hi : prefVal + skVal ≤ vHi := by
        rw [hvHi_eq, Fintype.sum_prod_type, hsplit_sum (fun i sBit => wHi i * (ents.count (some (i, sBit), h) : ℝ))]
        refine add_le_add ?_ ?_
        · refine le_of_eq (Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun sBit _ => ?_)
          have hi : (⟨i.val, lt_of_lt_of_le i.isLt hN⟩ : Fin n).val < Nexact := i.isLt
          have hcnt : (pref i sBit h).val = ents.count (some (⟨i.val, lt_of_lt_of_le i.isLt hN⟩, sBit), h) :=
            prefix_counts_val L Nexact hN pCur 0 (PowerLaw.older H w) i sBit h
          simp [wHi, hi, hcnt]
        · refine Finset.sum_le_sum fun i _ => ?_
          by_cases hi : Nexact ≤ i.val
          · have hni : ¬ i.val < Nexact := not_lt.mpr hi
            simp only [hi, ite_true]
            refine Finset.sum_le_sum fun sBit _ => ?_
            have hg := (hgood i hi sBit).2
            have hmul := mul_le_mul_of_nonneg_left hg (hwSk_nonneg i)
            simpa [wHi, hni, mul_assoc, mul_left_comm, mul_comm] using hmul
          · simp [hi]
      have repLo := PowerLaw.report_entries a0 b0 L H hcutoff wLo
        (fun p j i s hEq => (hlocal p j i s hEq).1) pCur 0 (PowerLaw.older H w) h (by simp [PowerLaw.older])
      have repHi := PowerLaw.report_entries a0 b0 L H hcutoff wHi
        (fun p j i s hEq => (hlocal p j i s hEq).2) pCur 0 (PowerLaw.older H w) h (by simp [PowerLaw.older])
      simp only [Nat.zero_add, Nat.zero_le, max_eq_left] at repLo repHi
      rw [PowerLaw.selected_older b H w] at repLo repHi
      rw [PowerLaw.selected_older a H w] at repLo repHi
      have htail : PowerLaw.tail b (H + 1) ≤ δ :=
        (PowerLaw.tail_le b0.le (Nat.le_succ H)).trans hd
      have htail_pos : 0 ≤ δ := (PowerLaw.tail_pos b (H + 1)).le.trans htail
      have hval_def : (∑ i : Fin Nexact, ∑ sBit : Bool,
            wDet ⟨i.val, lt_of_lt_of_le i.isLt hN⟩ * ((pref i sBit h).val : ℝ)) +
          (∑ i : Fin n, if Nexact ≤ i.val then
            ∑ sBit : Bool, wSk i * geomEst (sk (i, sBit, h)) else 0) = prefVal + skVal := rfl
      rw [hval_def]
      constructor
      · linarith [repLo.1, hlo_le, htail]
      · linarith [repHi.2, hle_hi, htail_pos]
    have hfail_le :
        (∑ sk : SketchRegs n B,
          if PowerLaw.Accurate a b δ w (M.read pCur (h, pref, sk)) then 0 else sketchProductDist B cAll sk) ≤
        ∑ sk : SketchRegs n B, if Good sk then 0 else sketchProductDist B cAll sk := by
      refine Finset.sum_le_sum fun sk _ => ?_
      by_cases hg : Good sk
      · have hok := hgood_ok sk hg
        rw [ite_true_eq hok, ite_true_eq hg]
      · rw [ite_false_eq hg]
        by_cases ha_ok : PowerLaw.Accurate a b δ w (M.read pCur (h, pref, sk))
        · rw [ite_true_eq ha_ok]
          exact sketchProduct_nonneg B cAll sk
        · rw [ite_false_eq ha_ok]
    have hunion :
        (∑ sk : SketchRegs n B, if Good sk then 0 else sketchProductDist B cAll sk) ≤
        ∑ i : Fin n, if Nexact ≤ i.val then
          ∑ sBit : Bool,
            ∑ sk : SketchRegs n B,
              if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                 geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
              then 0 else sketchProductDist B cAll sk
        else 0 := by
      have hpt : ∀ sk : SketchRegs n B,
          (if Good sk then 0 else sketchProductDist B cAll sk) ≤
          ∑ i : Fin n, if Nexact ≤ i.val then
            ∑ sBit : Bool,
              if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                 geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
              then 0 else sketchProductDist B cAll sk
          else 0 := by
        intro sk
        have hnn := sketchProduct_nonneg B cAll sk
        by_cases hg : Good sk
        · rw [ite_true_eq hg]
          refine Finset.sum_nonneg fun i _ => ?_
          by_cases hi : Nexact ≤ i.val
          · simp only [hi, ite_true]
            refine Finset.sum_nonneg fun sBit _ => ?_
            split <;> [exact le_rfl; exact hnn]
          · simp [hi]
        · rw [ite_false_eq hg]
          have hbad : ∃ i : Fin n, Nexact ≤ i.val ∧ ∃ sBit : Bool,
              ¬ ((cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                 geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i) := by
            by_contra! hall
            exact hg hall
          obtain ⟨i0, hi0, s0, hs0⟩ := hbad
          have hnn_s : ∀ b' ∈ (Finset.univ : Finset Bool),
              (0 : ℝ) ≤ if (cAll (i0, b', h) : ℝ) / lam i0 ≤ geomEst (sk (i0, b', h)) ∧
                 geomEst (sk (i0, b', h)) ≤ (cAll (i0, b', h) : ℝ) * lam i0
                then 0 else sketchProductDist B cAll sk := by
            intro b' _; split <;> [exact le_rfl; exact hnn]
          have h1 :
              (if (cAll (i0, s0, h) : ℝ) / lam i0 ≤ geomEst (sk (i0, s0, h)) ∧
                  geomEst (sk (i0, s0, h)) ≤ (cAll (i0, s0, h) : ℝ) * lam i0
               then 0 else sketchProductDist B cAll sk) ≤
              ∑ sBit : Bool,
                if (cAll (i0, sBit, h) : ℝ) / lam i0 ≤ geomEst (sk (i0, sBit, h)) ∧
                   geomEst (sk (i0, sBit, h)) ≤ (cAll (i0, sBit, h) : ℝ) * lam i0
                then 0 else sketchProductDist B cAll sk :=
            Finset.single_le_sum hnn_s (Finset.mem_univ s0)
          have hnn_i : ∀ i' ∈ (Finset.univ : Finset (Fin n)),
              (0 : ℝ) ≤ if Nexact ≤ i'.val then
                ∑ sBit : Bool,
                  if (cAll (i', sBit, h) : ℝ) / lam i' ≤ geomEst (sk (i', sBit, h)) ∧
                     geomEst (sk (i', sBit, h)) ≤ (cAll (i', sBit, h) : ℝ) * lam i'
                  then 0 else sketchProductDist B cAll sk
              else 0 := by
            intro i' _
            by_cases hi' : Nexact ≤ i'.val
            · rw [ite_true_eq hi']
              exact Finset.sum_nonneg fun sBit _ => by split <;> [exact le_rfl; exact hnn]
            · rw [ite_false_eq hi']
          have h2 :
              (if Nexact ≤ i0.val then
                ∑ sBit : Bool,
                  if (cAll (i0, sBit, h) : ℝ) / lam i0 ≤ geomEst (sk (i0, sBit, h)) ∧
                     geomEst (sk (i0, sBit, h)) ≤ (cAll (i0, sBit, h) : ℝ) * lam i0
                  then 0 else sketchProductDist B cAll sk
               else 0) ≤
              ∑ i : Fin n, if Nexact ≤ i.val then
                ∑ sBit : Bool,
                  if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                     geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
                  then 0 else sketchProductDist B cAll sk
              else 0 :=
            Finset.single_le_sum hnn_i (Finset.mem_univ i0)
          simp only [hs0, ite_false, hi0, ite_true] at h1 h2
          exact h1.trans h2
      calc
        (∑ sk : SketchRegs n B, if Good sk then 0 else sketchProductDist B cAll sk)
            ≤ ∑ sk : SketchRegs n B, ∑ i : Fin n, if Nexact ≤ i.val then
                ∑ sBit : Bool,
                  if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                     geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
                  then 0 else sketchProductDist B cAll sk
              else 0 := Finset.sum_le_sum fun sk _ => hpt sk
        _ = ∑ i : Fin n, ∑ sk : SketchRegs n B, if Nexact ≤ i.val then
                ∑ sBit : Bool,
                  if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                     geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
                  then 0 else sketchProductDist B cAll sk
              else 0 := Finset.sum_comm
        _ = ∑ i : Fin n, if Nexact ≤ i.val then
                ∑ sBit : Bool,
                  ∑ sk : SketchRegs n B,
                    if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                       geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
                    then 0 else sketchProductDist B cAll sk
              else 0 := by
              refine Finset.sum_congr rfl fun i _ => ?_
              by_cases hi : Nexact ≤ i.val
              · simp only [hi, ite_true]
                rw [Finset.sum_comm]
              · simp [hi]
    have hrow : ∀ i : Fin n,
        (if Nexact ≤ i.val then
          ∑ sBit : Bool,
            ∑ sk : SketchRegs n B,
              if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                 geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
              then 0 else sketchProductDist B cAll sk
        else 0) ≤
        if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0 := by
      intro i
      by_cases hi : Nexact ≤ i.val
      · simp only [hi, ite_true]
        have hsBit : ∀ sBit : Bool,
            (∑ sk : SketchRegs n B,
              if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                 geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
              then 0 else sketchProductDist B cAll sk) ≤
            2 / ((L.p i.val : ℝ) + 2) ^ (γ / 3) := by
          intro sBit
          let Pcell (k : Fin (B + 2)) : Prop :=
            (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst k ∧ geomEst k ≤ (cAll (i, sBit, h) : ℝ) * lam i
          have hmarg :
              (∑ sk : SketchRegs n B,
                if ¬ Pcell (sk (i, sBit, h)) then sketchProductDist B cAll sk else 0) =
              ∑ k : Fin (B + 2),
                if ¬ Pcell k then maxGeomPMF B (cAll (i, sBit, h)) k else 0 :=
            sketchProduct_marginal B cAll (i, sBit, h) (fun k => ¬ Pcell k)
          have hEq1 :
              (∑ sk : SketchRegs n B,
                if Pcell (sk (i, sBit, h)) then 0 else sketchProductDist B cAll sk) =
              ∑ k : Fin (B + 2),
                if Pcell k then 0 else maxGeomPMF B (cAll (i, sBit, h)) k := by
            have hl : ∀ sk : SketchRegs n B,
                (if Pcell (sk (i, sBit, h)) then 0 else sketchProductDist B cAll sk) =
                if ¬ Pcell (sk (i, sBit, h)) then sketchProductDist B cAll sk else 0 := by
              intro sk
              by_cases hp : Pcell (sk (i, sBit, h)) <;> simp [hp]
            have hr' : ∀ k : Fin (B + 2),
                (if ¬ Pcell k then maxGeomPMF B (cAll (i, sBit, h)) k else 0) =
                if Pcell k then 0 else maxGeomPMF B (cAll (i, sBit, h)) k := by
              intro k
              by_cases hp : Pcell k <;> simp [hp]
            simp_rw [hl]
            rw [hmarg]
            refine Finset.sum_congr rfl fun k _ => hr' k
          change (∑ sk : SketchRegs n B,
              if Pcell (sk (i, sBit, h)) then 0 else sketchProductDist B cAll sk) ≤ _
          rw [hEq1]
          have hcap : cAll (i, sBit, h) ≤ 2 ^ B := by
            have hc := PowerLaw.count_capacity L pCur i sBit h (PowerLaw.older H w) 0
            have hw := shifted_width_le_two_pow_B hr H N i.val
            have hc2 : cAll (i, sBit, h) ≤ 2 * L.w i.val := by dsimp [cAll, ents]; omega
            exact hc2.trans hw
          exact maxGeomPMF_tail hcap (hlam_ge1 i)
        have hsum_s :
            (∑ sBit : Bool,
              ∑ sk : SketchRegs n B,
                if (cAll (i, sBit, h) : ℝ) / lam i ≤ geomEst (sk (i, sBit, h)) ∧
                   geomEst (sk (i, sBit, h)) ≤ (cAll (i, sBit, h) : ℝ) * lam i
                then 0 else sketchProductDist B cAll sk) ≤
            (∑ _sBit : Bool, 2 / ((L.p i.val : ℝ) + 2) ^ (γ / 3)) :=
          Finset.sum_le_sum fun sBit _ => hsBit sBit
        have hsum_2 : (∑ _sBit : Bool, (2 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3)) =
            4 / ((L.p i.val : ℝ) + 2) ^ (γ / 3) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_bool, nsmul_eq_mul,
            Nat.cast_ofNat]
          ring
        exact hsum_s.trans_eq hsum_2
      · simp [hi]
    have hsum_tail :
        (∑ i : Fin n, if Nexact ≤ i.val then (4 : ℝ) / ((L.p i.val : ℝ) + 2) ^ (γ / 3) else 0) ≤ η :=
      htailBound N N1 H hη
    exact hfail_le.trans (hunion.trans ((Finset.sum_le_sum fun i _ => hrow i).trans hsum_tail))
  · set E := (H.log2 + 4).log2 + 1
    have hE1 : 1 ≤ E := Nat.succ_le_succ (Nat.zero_le _)
    have hE2 : 1 ≤ E ^ 2 := by rw [sq]; exact Nat.mul_pos hE1 hE1
    have hpref_card : Fintype.card (PrefixRegs L Nexact) ≤ 2 ^ (Cp * (Lη + 1)) := by
      have hMN : Nexact ≤ N + (N1 + m0) := by
        dsimp [Nexact]
        exact (min_le_right _ _).trans (by omega)
      have h1 := prefix_regs_card hr cap N n Nexact hN (N1 + m0) hMN
      have h2 := hCp Lη
      exact h1.trans (Nat.pow_le_pow_right (by decide) h2)
    have hpref_card' : Fintype.card (PrefixRegs L Nexact) ≤ 2 ^ (Cp * (Lη + E ^ 2)) :=
      hpref_card.trans (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left Cp (by omega)))
    have hB_bound : B + 2 ≤ 2 ^ E := log2_plus_4_bound H
    have hn_bound : n ≤ (N + Dr + 1) * E := by
      have hd_le := depth_le_const_mul hr H
      change PowerLaw.depth r H ≤ Dr * E at hd_le
      have hNE : N ≤ N * E := Nat.le_mul_of_pos_right N hE1
      change N + (PowerLaw.depth r H + 1) ≤ (N + Dr + 1) * E
      nlinarith
    have hsk_idx : Fintype.card (SketchIdx n) = 4 * n := by
      simp [SketchIdx, Fintype.card_prod, Fintype.card_fin, Fintype.card_bool]
      ring
    have hsk_card : Fintype.card (SketchRegs n B) ≤ 2 ^ (4 * (N + Dr + 1) * (Lη + E ^ 2)) := by
      calc
        Fintype.card (SketchRegs n B) = (B + 2) ^ (4 * n) := by
          rw [Fintype.card_fun, Fintype.card_fin, hsk_idx]
        _ ≤ (2 ^ E) ^ (4 * n) := Nat.pow_le_pow_left hB_bound _
        _ = 2 ^ (E * (4 * n)) := by rw [← pow_mul]
        _ ≤ 2 ^ (E * (4 * ((N + Dr + 1) * E))) := by
              refine Nat.pow_le_pow_right (by decide) ?_
              exact Nat.mul_le_mul_left E (Nat.mul_le_mul_left 4 hn_bound)
        _ = 2 ^ (4 * (N + Dr + 1) * E ^ 2) := by congr 1; ring
        _ ≤ 2 ^ (4 * (N + Dr + 1) * (Lη + E ^ 2)) := by
              refine Nat.pow_le_pow_right (by decide) ?_
              exact Nat.mul_le_mul_left (4 * (N + Dr + 1)) (Nat.le_add_left _ _)
    have h2_card : Fintype.card Bool ≤ 2 ^ (1 * (Lη + E ^ 2)) := by
      rw [Fintype.card_bool]
      have hle : 1 ≤ 1 * (Lη + E ^ 2) := by omega
      exact (show 2 = 2 ^ 1 by norm_num) ▸ Nat.pow_le_pow_right (by decide) hle
    calc
      Fintype.card (Bool × PrefixRegs L Nexact × SketchRegs n B)
          = Fintype.card Bool * (Fintype.card (PrefixRegs L Nexact) * Fintype.card (SketchRegs n B)) := by
            simp only [Fintype.card_prod]
      _ ≤ 2 ^ (1 * (Lη + E ^ 2)) * (2 ^ (Cp * (Lη + E ^ 2)) * 2 ^ (4 * (N + Dr + 1) * (Lη + E ^ 2))) :=
            Nat.mul_le_mul h2_card (Nat.mul_le_mul hpref_card' hsk_card)
      _ = 2 ^ ((1 + Cp + 4 * (N + Dr + 1)) * (Lη + E ^ 2)) := by
            rw [← pow_add, ← pow_add]
            congr 1
            ring

end
end RandomizedCheckpoint
