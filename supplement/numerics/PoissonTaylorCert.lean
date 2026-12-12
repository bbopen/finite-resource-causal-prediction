import IEEE754Directed
import LeanCert.Tactic

/-!
# Poisson, Taylor, and Transcendental Enclosures via FloatLib + LeanCert (Pure Kernel Mode)

Formally verifies the `libm`-free Poisson and exponential enclosure routines used across Part VI:
- Alternating Taylor partial-sum lower and upper bounds for `exp(-r)` on `r ≥ 0`
- Directed-rounded even/odd summation in IEEE-754 `binary64` (`exp_neg_small_interval`) and `M = 13` remainder `< 37 / 10^36`
- Binary-squaring range reduction in `ScaledInterval64` (`exp_neg_scaled`)
- Mode-anchored Poisson recurrence bounds for both the Heat3D `exp`-scaled engine and the QVBS relative-mass normalization engine
- Pure-kernel `leancert` transcendental constants (`exp(-1/2)`, `exp(-1)`, `[0, 1/2]` enclosure, Poisson peaks, `p53` Michaelis--Menten rate cap and steady-state bracket arithmetic)
-/

namespace PoissonTaylorCert

open FloatLib.Floats.Formats.BinaryInterchange
open IEEE754Directed

/-! ## 1. Alternating Taylor series bounds for `exp(-r)` on `r ≥ 0` -/

noncomputable def expNegErr (n : ℕ) (r : ℝ) : ℝ :=
  (-1 : ℝ) ^ n * (Real.exp (-r) - ∑ k ∈ Finset.range n, (-r) ^ k / (Nat.factorial k : ℝ))

private lemma expNegErr_zero (r : ℝ) : expNegErr 0 r = Real.exp (-r) := by
  simp [expNegErr]

private lemma expNegErr_succ_at_zero (n : ℕ) : expNegErr (n + 1) 0 = 0 := by
  simp only [expNegErr, neg_zero, Real.exp_zero, Finset.sum_range_succ']
  simp

private lemma hasDerivAt_negPowDiv (k : ℕ) (r : ℝ) :
    HasDerivAt (fun t : ℝ => (-t) ^ (k + 1) / (Nat.factorial (k + 1) : ℝ))
      (-((-r) ^ k / (Nat.factorial k : ℝ))) r := by
  have hneg : HasDerivAt (fun t : ℝ => -t) (-1) r := (hasDerivAt_id r).neg
  have hpow : HasDerivAt (fun t : ℝ => (-t) ^ (k + 1))
      (((k + 1 : ℕ) : ℝ) * (-r) ^ k * (-1)) r := by
    convert hneg.pow (k + 1) using 1
    simp [Nat.cast_add, Nat.cast_one]
  have hdiv := hpow.div_const (Nat.factorial (k + 1) : ℝ)
  refine hdiv.congr_deriv ?_
  have hfact : (Nat.factorial (k + 1) : ℝ) = ((k + 1 : ℕ) : ℝ) * (Nat.factorial k : ℝ) := by
    rw [Nat.factorial_succ, Nat.cast_mul]
  have hkp1 : ((k + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
  rw [hfact]
  field_simp [hkp1]

private lemma hasDerivAt_expNegErr_succ (n : ℕ) (r : ℝ) :
    HasDerivAt (expNegErr (n + 1)) (expNegErr n r) r := by
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (-Real.exp (-r)) r := by
    have hneg : HasDerivAt (fun t : ℝ => -t) (-1) r := (hasDerivAt_id r).neg
    exact hneg.exp.congr_deriv (by ring)
  have hsum : HasDerivAt (fun t : ℝ => ∑ k ∈ Finset.range (n + 1),
      (-t) ^ k / (Nat.factorial k : ℝ))
      (-∑ k ∈ Finset.range n, (-r) ^ k / (Nat.factorial k : ℝ)) r := by
    have hfun : (fun t : ℝ => ∑ k ∈ Finset.range (n + 1), (-t) ^ k / (Nat.factorial k : ℝ)) =
        fun t : ℝ => (1 : ℝ) + ∑ k ∈ Finset.range n, (-t) ^ (k + 1) / (Nat.factorial (k + 1) : ℝ) := by
      ext t
      rw [Finset.sum_range_succ']
      simp [add_comm]
    rw [hfun]
    have hrest : HasDerivAt (fun t : ℝ => ∑ k ∈ Finset.range n,
        (-t) ^ (k + 1) / (Nat.factorial (k + 1) : ℝ))
        (∑ k ∈ Finset.range n, -((-r) ^ k / (Nat.factorial k : ℝ))) r :=
      HasDerivAt.fun_sum (u := Finset.range n) (fun k _ => hasDerivAt_negPowDiv k r)
    simpa [Finset.sum_neg_distrib, zero_add] using (hasDerivAt_const r (1 : ℝ)).fun_add hrest
  have hdiff := hexp.sub hsum
  have hmul := hdiff.const_mul ((-1 : ℝ) ^ (n + 1))
  refine hmul.congr_deriv ?_
  simp only [expNegErr, pow_succ]
  ring

theorem expNegErr_nonneg : ∀ (n : ℕ) (r : ℝ), 0 ≤ r → 0 ≤ expNegErr n r
  | 0, r, _ => by rw [expNegErr_zero]; exact (Real.exp_pos (-r)).le
  | n + 1, r, hr => by
      have ih : ∀ x ∈ Set.Ici (0 : ℝ), 0 ≤ expNegErr n x := fun x hx => expNegErr_nonneg n x hx
      have hmono : MonotoneOn (expNegErr (n + 1)) (Set.Ici (0 : ℝ)) :=
        monotoneOn_of_deriv_nonneg (convex_Ici 0)
          (fun x _ => (hasDerivAt_expNegErr_succ n x).continuousAt.continuousWithinAt)
          (fun x _ => (hasDerivAt_expNegErr_succ n x).differentiableAt.differentiableWithinAt)
          (fun x hx => by
            rw [interior_Ici] at hx
            rw [(hasDerivAt_expNegErr_succ n x).deriv]
            exact ih x (Set.mem_Ici.mpr hx.le))
      have hle := hmono (by simp : (0 : ℝ) ∈ Set.Ici (0 : ℝ)) hr (by simpa using hr)
      rwa [expNegErr_succ_at_zero] at hle

theorem exp_neg_alt_lower (M : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    ∑ k ∈ Finset.range (2 * M), (-r) ^ k / (Nat.factorial k : ℝ) ≤ Real.exp (-r) := by
  have h := expNegErr_nonneg (2 * M) r hr
  have hpow : (-1 : ℝ) ^ (2 * M) = 1 := by simp [pow_mul]
  rw [expNegErr, hpow, one_mul] at h
  linarith

theorem exp_neg_alt_upper (M : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    Real.exp (-r) ≤ ∑ k ∈ Finset.range (2 * M + 1), (-r) ^ k / (Nat.factorial k : ℝ) := by
  have h := expNegErr_nonneg (2 * M + 1) r hr
  have hpow : (-1 : ℝ) ^ (2 * M + 1) = -1 := by simp [pow_add, pow_mul]
  rw [expNegErr, hpow] at h
  linarith

private lemma negPow_even_odd_split (M : ℕ) (r : ℝ) :
    ∑ k ∈ Finset.range (2 * M + 1), (-r) ^ k / (Nat.factorial k : ℝ) =
      (∑ j ∈ Finset.range (M + 1), r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)) -
        (∑ j ∈ Finset.range M, r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)) := by
  induction M with
  | zero => simp
  | succ m ih =>
      have hlhs :
          ∑ k ∈ Finset.range (2 * (m + 1) + 1), (-r) ^ k / (Nat.factorial k : ℝ) =
            (∑ k ∈ Finset.range (2 * m + 1), (-r) ^ k / (Nat.factorial k : ℝ)) +
              (-r) ^ (2 * m + 1) / (Nat.factorial (2 * m + 1) : ℝ) +
              (-r) ^ (2 * m + 1 + 1) / (Nat.factorial (2 * m + 1 + 1) : ℝ) := by
        rw [show 2 * (m + 1) + 1 = (2 * m + 1) + 1 + 1 by omega,
          Finset.sum_range_succ, Finset.sum_range_succ]
      have hrhs1 :
          ∑ j ∈ Finset.range (m + 1 + 1), r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ) =
            (∑ j ∈ Finset.range (m + 1), r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)) +
              r ^ (2 * (m + 1)) / (Nat.factorial (2 * (m + 1)) : ℝ) :=
        Finset.sum_range_succ (fun j => r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)) (m + 1)
      have hrhs2 :
          ∑ j ∈ Finset.range (m + 1), r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ) =
            (∑ j ∈ Finset.range m, r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)) +
              r ^ (2 * m + 1) / (Nat.factorial (2 * m + 1) : ℝ) :=
        Finset.sum_range_succ (fun j => r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)) m
      have heven : (-r) ^ (2 * m + 1 + 1) = r ^ (2 * (m + 1)) := by
        rw [show 2 * m + 1 + 1 = 2 * (m + 1) by omega, pow_mul, neg_sq, ← pow_mul]
      have hodd : (-r) ^ (2 * m + 1) = -(r ^ (2 * m + 1)) := by simp [pow_add, pow_mul]
      rw [hlhs, ih, hrhs1, hrhs2, heven, hodd,
        show 2 * m + 1 + 1 = 2 * (m + 1) by omega]
      ring

theorem exp_neg_even_odd_bracket (M : ℕ) {r : ℝ} (hr : 0 ≤ r) :
    let sumEven := ∑ j ∈ Finset.range (M + 1), r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)
    let sumOdd := ∑ j ∈ Finset.range M, r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)
    let lastEven := r ^ (2 * M) / (Nat.factorial (2 * M) : ℝ)
    max 0 ((sumEven - lastEven) - sumOdd) ≤ Real.exp (-r) ∧
      Real.exp (-r) ≤ sumEven - sumOdd := by
  intro sumEven sumOdd lastEven
  have hup := exp_neg_alt_upper M hr
  rw [negPow_even_odd_split M r] at hup
  have hlo := exp_neg_alt_lower M hr
  have hsplitLo : ∑ k ∈ Finset.range (2 * M), (-r) ^ k / (Nat.factorial k : ℝ) =
      (sumEven - lastEven) - sumOdd := by
    have hupEq := negPow_even_odd_split M r
    rw [Finset.sum_range_succ] at hupEq
    have heven : (-r) ^ (2 * M) = r ^ (2 * M) := by rw [pow_mul, pow_mul, neg_sq]
    rw [heven] at hupEq
    dsimp only [sumEven, sumOdd, lastEven]
    linarith
  rw [hsplitLo] at hlo
  exact ⟨max_le (Real.exp_pos (-r)).le hlo, hup⟩

def listSumDown : List (Model Bin64) → Model Bin64 :=
  List.foldl (fun acc x => Model.add acc x (mode := .down)) (Model.zero Bin64 false)

def listSumUp : List (Model Bin64) → Model Bin64 :=
  List.foldl (fun acc x => Model.add acc x (mode := .up)) (Model.zero Bin64 false)

def foldSumDownFinite : Model Bin64 → List (Model Bin64) → Prop
  | acc, [] => Model.isFinite acc = true
  | acc, x :: rest =>
      Model.isFinite acc = true ∧ Model.isFinite x = true ∧
        foldSumDownFinite (Model.add acc x (mode := .down)) rest

def foldSumUpFinite : Model Bin64 → List (Model Bin64) → Prop
  | acc, [] => Model.isFinite acc = true
  | acc, x :: rest =>
      Model.isFinite acc = true ∧ Model.isFinite x = true ∧
        foldSumUpFinite (Model.add acc x (mode := .up)) rest

private lemma foldSumDownFinite_isFinite_head
    {acc x : Model Bin64} {rest : List (Model Bin64)}
    (h : foldSumDownFinite acc (x :: rest)) :
    Model.isFinite (Model.add acc x (mode := .down)) = true := by
  cases rest with
  | nil => exact h.2.2
  | cons _ _ => exact h.2.2.1

private lemma foldSumUpFinite_isFinite_head
    {acc x : Model Bin64} {rest : List (Model Bin64)}
    (h : foldSumUpFinite acc (x :: rest)) :
    Model.isFinite (Model.add acc x (mode := .up)) = true := by
  cases rest with
  | nil => exact h.2.2
  | cons _ _ => exact h.2.2.1

lemma foldSumDownFinite_isFinite_foldl :
    ∀ (xs : List (Model Bin64)) (acc : Model Bin64),
      foldSumDownFinite acc xs →
      Model.isFinite (List.foldl (fun a y => Model.add a y (mode := .down)) acc xs) = true
  | [], _, h => h
  | _ :: rest, _, h => foldSumDownFinite_isFinite_foldl rest _ h.2.2

lemma foldSumUpFinite_isFinite_foldl :
    ∀ (xs : List (Model Bin64)) (acc : Model Bin64),
      foldSumUpFinite acc xs →
      Model.isFinite (List.foldl (fun a y => Model.add a y (mode := .up)) acc xs) = true
  | [], _, h => h
  | _ :: rest, _, h => foldSumUpFinite_isFinite_foldl rest _ h.2.2

lemma listSumDown_le_aux :
    ∀ (fs : List (Model Bin64)) (rs : List ℝ) (acc : Model Bin64) (accR : ℝ)
      (hlen : fs.length = rs.length),
      Model.toReal acc ≤ accR →
      foldSumDownFinite acc fs →
      (∀ i (hi : i < rs.length), Model.toReal (fs[i]'(hlen ▸ hi)) ≤ rs[i]'hi) →
      Model.toReal (List.foldl (fun a y => Model.add a y (mode := .down)) acc fs) ≤
        accR + rs.sum := by
  intro fs rs acc accR hlen hacc hfin hmem
  exact directed_list_fold_sound
    (List.foldl fun a y => Model.add a y (mode := .down))
    (fun a rs => a + rs.sum)
    (fun a x => Model.add a x (mode := .down))
    (fun a r => a + r)
    (fun a aR => Model.toReal a ≤ aR)
    foldSumDownFinite
    (fun x r => Model.toReal x ≤ r)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun _ => by simp)
    (fun _ _ _ => by simp [add_assoc])
    (fun a aR x r _ hinv hf0 hr => by
      have hnxtFin := foldSumDownFinite_isFinite_head hf0
      have hadd := isFinite_toReal_add_down_le hf0.1 hf0.2.1 hnxtFin
      exact ⟨by linarith, hf0.2.2⟩)
    fs rs acc accR hlen hacc hfin hmem

lemma listSumUp_ge_aux :
    ∀ (fs : List (Model Bin64)) (rs : List ℝ) (acc : Model Bin64) (accR : ℝ)
      (hlen : fs.length = rs.length),
      accR ≤ Model.toReal acc →
      foldSumUpFinite acc fs →
      (∀ i (hi : i < rs.length), rs[i]'hi ≤ Model.toReal (fs[i]'(hlen ▸ hi))) →
      accR + rs.sum ≤
        Model.toReal (List.foldl (fun a y => Model.add a y (mode := .up)) acc fs) := by
  intro fs rs acc accR hlen hacc hfin hmem
  exact directed_list_fold_sound
    (List.foldl fun a y => Model.add a y (mode := .up))
    (fun a rs => a + rs.sum)
    (fun a x => Model.add a x (mode := .up))
    (fun a r => a + r)
    (fun a aR => aR ≤ Model.toReal a)
    foldSumUpFinite
    (fun x r => r ≤ Model.toReal x)
    (fun _ => rfl)
    (fun _ _ _ => rfl)
    (fun _ => by simp)
    (fun _ _ _ => by simp [add_assoc])
    (fun a aR x r _ hinv hf0 hr => by
      have hnxtFin := foldSumUpFinite_isFinite_head hf0
      have hadd := isFinite_le_toReal_add_up hf0.1 hf0.2.1 hnxtFin
      exact ⟨by linarith, hf0.2.2⟩)
    fs rs acc accR hlen hacc hfin hmem

private lemma listSumDown_ofFn_le (n : ℕ) (f : Fin n → Model Bin64) (r : ℕ → ℝ)
    (hfin : foldSumDownFinite (Model.zero Bin64 false) (List.ofFn f))
    (hle : ∀ i : Fin n, Model.toReal (f i) ≤ r i.1) :
    Model.toReal (listSumDown (List.ofFn f)) ≤ ∑ i ∈ Finset.range n, r i := by
  have hsum : (List.ofFn fun i : Fin n => r i.1).sum = ∑ i ∈ Finset.range n, r i := by
    rw [List.sum_ofFn, Fin.sum_univ_eq_sum_range r n]
  rw [← hsum]
  simpa [listSumDown] using
    listSumDown_le_aux (List.ofFn f) (List.ofFn fun i : Fin n => r i.1)
      (Model.zero Bin64 false) 0 (by simp) (by simp) hfin
      (fun i hi => by
        simp only [List.getElem_ofFn]
        exact hle ⟨i, by simpa using hi⟩)

private lemma listSumUp_ofFn_ge (n : ℕ) (f : Fin n → Model Bin64) (r : ℕ → ℝ)
    (hfin : foldSumUpFinite (Model.zero Bin64 false) (List.ofFn f))
    (hge : ∀ i : Fin n, r i.1 ≤ Model.toReal (f i)) :
    ∑ i ∈ Finset.range n, r i ≤ Model.toReal (listSumUp (List.ofFn f)) := by
  have hsum : (List.ofFn fun i : Fin n => r i.1).sum = ∑ i ∈ Finset.range n, r i := by
    rw [List.sum_ofFn, Fin.sum_univ_eq_sum_range r n]
  rw [← hsum]
  simpa [listSumUp] using
    listSumUp_ge_aux (List.ofFn f) (List.ofFn fun i : Fin n => r i.1)
      (Model.zero Bin64 false) 0 (by simp) (by simp) hfin
      (fun i hi => by
        simp only [List.getElem_ofFn]
        exact hge ⟨i, by simpa using hi⟩)

theorem exp_neg_even_odd_directed_bracket (M : ℕ) {r : ℝ} (hr : 0 ≤ r)
    (tLo tHi : ℕ → Model Bin64)
    (htLo : ∀ k ≤ 2 * M, Model.toReal (tLo k) ≤ r ^ k / (Nat.factorial k : ℝ))
    (htHi : ∀ k ≤ 2 * M, r ^ k / (Nat.factorial k : ℝ) ≤ Model.toReal (tHi k))
    (hFinELo : foldSumDownFinite (Model.zero Bin64 false)
      (List.ofFn fun j : Fin (M + 1) => tLo (2 * j.1)))
    (hFinOLo : foldSumDownFinite (Model.zero Bin64 false)
      (List.ofFn fun j : Fin M => tLo (2 * j.1 + 1)))
    (hFinEHi : foldSumUpFinite (Model.zero Bin64 false)
      (List.ofFn fun j : Fin (M + 1) => tHi (2 * j.1)))
    (hFinOHi : foldSumUpFinite (Model.zero Bin64 false)
      (List.ofFn fun j : Fin M => tHi (2 * j.1 + 1)))
    (htHi2MFin : Model.isFinite (tHi (2 * M)) = true)
    (hEvenM1Fin : Model.isFinite (Model.sub
      (listSumDown (List.ofFn fun j : Fin (M + 1) => tLo (2 * j.1)))
      (tHi (2 * M)) (mode := .down)) = true)
    (hLoFin : Model.isFinite (Model.sub
      (Model.sub (listSumDown (List.ofFn fun j : Fin (M + 1) => tLo (2 * j.1)))
        (tHi (2 * M)) (mode := .down))
      (listSumUp (List.ofFn fun j : Fin M => tHi (2 * j.1 + 1))) (mode := .down)) = true)
    (hHiFin : Model.isFinite (Model.sub
      (listSumUp (List.ofFn fun j : Fin (M + 1) => tHi (2 * j.1)))
      (listSumDown (List.ofFn fun j : Fin M => tLo (2 * j.1 + 1))) (mode := .up)) = true) :
    let sumEvenLo := listSumDown (List.ofFn fun j : Fin (M + 1) => tLo (2 * j.1))
    let sumOddLo := listSumDown (List.ofFn fun j : Fin M => tLo (2 * j.1 + 1))
    let sumEvenHi := listSumUp (List.ofFn fun j : Fin (M + 1) => tHi (2 * j.1))
    let sumOddHi := listSumUp (List.ofFn fun j : Fin M => tHi (2 * j.1 + 1))
    let lo := Model.sub (Model.sub sumEvenLo (tHi (2 * M)) (mode := .down)) sumOddHi (mode := .down)
    let hi := Model.sub sumEvenHi sumOddLo (mode := .up)
    max 0 (Model.toReal lo) ≤ Real.exp (-r) ∧ Real.exp (-r) ≤ Model.toReal hi := by
  intro sumEvenLo sumOddLo sumEvenHi sumOddHi lo hi
  have hbase := exp_neg_even_odd_bracket M hr
  dsimp only at hbase
  set evenExact : ℝ := ∑ j ∈ Finset.range (M + 1), r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)
  set oddExact : ℝ := ∑ j ∈ Finset.range M, r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)
  have hELoFin : Model.isFinite sumEvenLo = true :=
    foldSumDownFinite_isFinite_foldl _ _ hFinELo
  have hOLoFin : Model.isFinite sumOddLo = true :=
    foldSumDownFinite_isFinite_foldl _ _ hFinOLo
  have hEHiFin : Model.isFinite sumEvenHi = true :=
    foldSumUpFinite_isFinite_foldl _ _ hFinEHi
  have hOHiFin : Model.isFinite sumOddHi = true :=
    foldSumUpFinite_isFinite_foldl _ _ hFinOHi
  have hELoLe : Model.toReal sumEvenLo ≤ evenExact :=
    listSumDown_ofFn_le (M + 1) (fun j => tLo (2 * j.1))
      (fun j => r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)) hFinELo
      (fun j => htLo (2 * j.1) (by omega))
  have hOLoLe : Model.toReal sumOddLo ≤ oddExact :=
    listSumDown_ofFn_le M (fun j => tLo (2 * j.1 + 1))
      (fun j => r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)) hFinOLo
      (fun j => htLo (2 * j.1 + 1) (by omega))
  have hEHiGe : evenExact ≤ Model.toReal sumEvenHi :=
    listSumUp_ofFn_ge (M + 1) (fun j => tHi (2 * j.1))
      (fun j => r ^ (2 * j) / (Nat.factorial (2 * j) : ℝ)) hFinEHi
      (fun j => htHi (2 * j.1) (by omega))
  have hOHiGe : oddExact ≤ Model.toReal sumOddHi :=
    listSumUp_ofFn_ge M (fun j => tHi (2 * j.1 + 1))
      (fun j => r ^ (2 * j + 1) / (Nat.factorial (2 * j + 1) : ℝ)) hFinOHi
      (fun j => htHi (2 * j.1 + 1) (by omega))
  have h2mGe : r ^ (2 * M) / (Nat.factorial (2 * M) : ℝ) ≤ Model.toReal (tHi (2 * M)) :=
    htHi (2 * M) le_rfl
  have hsub1 := isFinite_toReal_sub_down_le hELoFin htHi2MFin hEvenM1Fin
  have hsub2 := isFinite_toReal_sub_down_le hEvenM1Fin hOHiFin hLoFin
  have hloBound : Model.toReal lo ≤ (evenExact - r ^ (2 * M) / (Nat.factorial (2 * M) : ℝ)) - oddExact := by
    dsimp only [lo]
    linarith
  have hsubUp := isFinite_le_toReal_sub_up hEHiFin hOLoFin hHiFin
  have hhiBound : evenExact - oddExact ≤ Model.toReal hi := by
    dsimp only [hi]
    linarith
  exact ⟨max_le (Real.exp_pos (-r)).le (hloBound.trans ((le_max_right _ _).trans hbase.1)),
    hbase.2.trans hhiBound⟩

theorem exp_neg_truncation_M13 :
    ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
      r ^ 26 / (Nat.factorial 26 : ℝ) ≤ (1 / 2 : ℝ) ^ 26 / (Nat.factorial 26 : ℝ) ∧
        (1 / 2 : ℝ) ^ 26 / (Nat.factorial 26 : ℝ) < (37 : ℝ) / 10 ^ 36 := by
  intro r hr
  refine ⟨?_, by norm_num [Nat.factorial]⟩
  exact div_le_div_of_nonneg_right (pow_le_pow_left₀ hr.1 hr.2 26) (by positivity)

/-! ## 2. Binary-squaring range reduction (`heat3d_common.hpp:180-204`) -/

private lemma exp_neg_pow_mul_sound
    {pow eRem : ScaledInterval64}
    (hpowValid : pow.ValidNonneg) (heRem : eRem.ValidNonneg)
    {n : ℕ} {r u : ℝ} (hu : u = (n : ℝ) * (1 / 2 : ℝ) + r)
    (hpowMem : pow.RealMem ((Real.exp (-(1 / 2 : ℝ))) ^ n))
    (heRemMem : eRem.RealMem (Real.exp (-r)))
    (hfinOutLo : Model.isFinite (scaledMul pow eRem).lo = true)
    (hfinOutHi : Model.isFinite (scaledMul pow eRem).hi = true)
    (hloOutNn : 0 ≤ Model.toReal (scaledMul pow eRem).lo) :
    (scaledMul pow eRem).ValidNonneg ∧
      (scaledMul pow eRem).RealMem (Real.exp (-u)) := by
  have hexpEq : Real.exp (-u) = (Real.exp (-(1 / 2 : ℝ))) ^ n * Real.exp (-r) := by
    rw [hu, show -((n : ℝ) * (1 / 2 : ℝ) + r) = (n : ℝ) * (-(1 / 2 : ℝ)) + (-r) by ring,
      Real.exp_add, Real.exp_nat_mul]
  rw [hexpEq]
  exact scaled_mul_sound hpowValid heRem hfinOutLo hfinOutHi hloOutNn hpowMem heRemMem

theorem exp_neg_range_reduction_sound
    {eHalf eRem : ScaledInterval64}
    (heHalf : eHalf.ValidNonneg) (heRem : eRem.ValidNonneg)
    (heHalfMem : eHalf.RealMem (Real.exp (-(1 / 2 : ℝ))))
    {n : ℕ} {r u : ℝ} (hu : u = (n : ℝ) * (1 / 2 : ℝ) + r)
    (heRemMem : eRem.RealMem (Real.exp (-r)))
    (hfinPow : ∀ k < n,
      Model.isFinite (scaledMul (scaledPow eHalf k) eHalf).lo = true ∧
      Model.isFinite (scaledMul (scaledPow eHalf k) eHalf).hi = true ∧
      0 ≤ Model.toReal (scaledMul (scaledPow eHalf k) eHalf).lo)
    (hfinOutLo : Model.isFinite (scaledMul (scaledPow eHalf n) eRem).lo = true)
    (hfinOutHi : Model.isFinite (scaledMul (scaledPow eHalf n) eRem).hi = true)
    (hloOutNn : 0 ≤ Model.toReal (scaledMul (scaledPow eHalf n) eRem).lo) :
    (scaledMul (scaledPow eHalf n) eRem).ValidNonneg ∧
      (scaledMul (scaledPow eHalf n) eRem).RealMem (Real.exp (-u)) := by
  have hpow := scaled_pow_sound eHalf heHalf hfinPow heHalfMem
  exact exp_neg_pow_mul_sound hpow.1 heRem hu hpow.2 heRemMem hfinOutLo hfinOutHi hloOutNn

theorem exp_neg_binary_squaring_sound
    {eHalf eRem : ScaledInterval64}
    (heRem : eRem.ValidNonneg)
    (heHalfMem : eHalf.RealMem (Real.exp (-(1 / 2 : ℝ))))
    {n : ℕ} {r u : ℝ} (hu : u = (n : ℝ) * (1 / 2 : ℝ) + r)
    (heRemMem : eRem.RealMem (Real.exp (-r)))
    (hfinTree : (scaledPowSqTree eHalf n).FiniteNonneg)
    (hfinOutLo : Model.isFinite (scaledMul (scaledPowSq eHalf n) eRem).lo = true)
    (hfinOutHi : Model.isFinite (scaledMul (scaledPowSq eHalf n) eRem).hi = true)
    (hloOutNn : 0 ≤ Model.toReal (scaledMul (scaledPowSq eHalf n) eRem).lo) :
    (scaledMul (scaledPowSq eHalf n) eRem).ValidNonneg ∧
      (scaledMul (scaledPowSq eHalf n) eRem).RealMem (Real.exp (-u)) := by
  have hpow := scaled_pow_sq_sound eHalf n hfinTree heHalfMem
  exact exp_neg_pow_mul_sound hpow.1 heRem hu hpow.2 heRemMem hfinOutLo hfinOutHi hloOutNn

/-! ## 3. Poisson weights and both Heat3D & QVBS mode-anchored engines -/

noncomputable def poissonW (k : ℕ) (u : ℝ) : ℝ :=
  Real.exp (-u) * u ^ k / (Nat.factorial k : ℝ)

noncomputable def poissonTail (K : ℕ) (u : ℝ) : ℝ :=
  1 - ∑ k ∈ Finset.range (K + 1), poissonW k u

theorem poissonW_nonneg (k : ℕ) {u : ℝ} (hu : 0 ≤ u) : 0 ≤ poissonW k u := by
  unfold poissonW
  positivity

theorem poissonW_succ (k : ℕ) (u : ℝ) :
    poissonW (k + 1) u = poissonW k u * (u / ((k + 1 : ℕ) : ℝ)) := by
  unfold poissonW
  rw [pow_succ, Nat.factorial_succ, Nat.cast_mul]
  have h1 : (Nat.factorial k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero k)
  have h2 : ((k + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
  field_simp [h1, h2]

theorem poissonW_pred (k : ℕ) (hk : 1 ≤ k) {u : ℝ} (hu : 0 < u) :
    poissonW (k - 1) u = poissonW k u * ((k : ℝ) / u) := by
  rcases Nat.exists_eq_succ_of_ne_zero (by omega : k ≠ 0) with ⟨m, rfl⟩
  have h := poissonW_succ m u
  have hm1 : ((m + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero m)
  have hu0 : u ≠ 0 := hu.ne'
  simp only [Nat.succ_sub_one]
  rw [h]
  field_simp [hm1, hu0]

lemma poissonW_summable (u : ℝ) : Summable (fun k => poissonW k u) := by
  have h : (fun k => poissonW k u) = fun k => Real.exp (-u) * (u ^ k / (Nat.factorial k : ℝ)) := by
    funext k; unfold poissonW; ring
  rw [h]
  exact (Real.summable_pow_div_factorial u).mul_left (Real.exp (-u))

theorem poissonW_tsum_eq_one (u : ℝ) : (∑' k : ℕ, poissonW k u) = 1 := by
  have h : (∑' k : ℕ, poissonW k u) = Real.exp (-u) * ∑' k : ℕ, u ^ k / (Nat.factorial k : ℝ) := by
    rw [← tsum_mul_left]
    refine tsum_congr fun k => ?_
    unfold poissonW; ring
  have htsum : (∑' k : ℕ, u ^ k / (Nat.factorial k : ℝ)) = Real.exp u := by
    have hexp : NormedSpace.exp u = ∑' k : ℕ, u ^ k / (Nat.factorial k : ℝ) :=
      congr_fun NormedSpace.exp_eq_tsum_div u
    simpa [Real.exp_eq_exp_ℝ] using hexp.symm
  rw [h, htsum, ← Real.exp_add]
  simp

theorem poissonTail_eq_tsum_drop (K : ℕ) (u : ℝ) :
    poissonTail K u = ∑' j : ℕ, poissonW (K + 1 + j) u := by
  have hsum := poissonW_summable u
  have hsplit := hsum.sum_add_tsum_nat_add (K + 1)
  rw [poissonW_tsum_eq_one u] at hsplit
  unfold poissonTail
  have hshift : (∑' j : ℕ, poissonW (j + (K + 1)) u) = ∑' j : ℕ, poissonW (K + 1 + j) u := by
    refine tsum_congr fun j => by rw [add_comm]
  linarith [hshift]

theorem poisson_step_down_sound
    {cur : ScaledInterval64} (hcur : cur.ValidNonneg)
    {k : ℕ} (hk : 1 ≤ k) (hk53 : k < 2 ^ 53)
    {uHat : Model Bin64} (huFin : Model.isFinite uHat = true)
    (huPos : 0 < Model.toReal uHat) (huZero : Model.isZero uHat = false)
    (hcurMem : cur.RealMem (poissonW k (Model.toReal uHat)))
    (hqLoFin : Model.isFinite (Model.div (natToBinary64 k) uHat (mode := .down)) = true)
    (hqHiFin : Model.isFinite (Model.div (natToBinary64 k) uHat (mode := .up)) = true)
    (hfacLoNn : 0 ≤ Model.toReal (Model.div (natToBinary64 k) uHat (mode := .down)))
    (hresLoFin : Model.isFinite (scaledMul cur {
      lo := Model.div (natToBinary64 k) uHat (mode := .down)
      hi := Model.div (natToBinary64 k) uHat (mode := .up)
      exp2 := 0 }).lo = true)
    (hresHiFin : Model.isFinite (scaledMul cur {
      lo := Model.div (natToBinary64 k) uHat (mode := .down)
      hi := Model.div (natToBinary64 k) uHat (mode := .up)
      exp2 := 0 }).hi = true)
    (hresLoNn : 0 ≤ Model.toReal (scaledMul cur {
      lo := Model.div (natToBinary64 k) uHat (mode := .down)
      hi := Model.div (natToBinary64 k) uHat (mode := .up)
      exp2 := 0 }).lo) :
    let fac : ScaledInterval64 :=
      { lo := Model.div (natToBinary64 k) uHat (mode := .down)
        hi := Model.div (natToBinary64 k) uHat (mode := .up)
        exp2 := 0 }
    (scaledMul cur fac).ValidNonneg ∧
      (scaledMul cur fac).RealMem (poissonW (k - 1) (Model.toReal uHat)) := by
  intro fac
  have hkEx := binary64_ofNat_exact k hk53 .nearest
  have hqLo := isFinite_toReal_div_down_le hkEx.1 huFin huZero hqLoFin
  have hqHi := isFinite_le_toReal_div_up hkEx.1 huFin huZero hqHiFin
  rw [hkEx.2] at hqLo hqHi
  have hfacVal : fac.ValidNonneg := ⟨hqLoFin, hqHiFin, hfacLoNn, hqLo.trans hqHi⟩
  have hfacMem : fac.RealMem ((k : ℝ) / Model.toReal uHat) := by
    simpa [fac, ScaledInterval64.RealMem] using And.intro hqLo hqHi
  rw [poissonW_pred k hk huPos]
  exact scaled_mul_sound hcur hfacVal hresLoFin hresHiFin hresLoNn hcurMem hfacMem

theorem poisson_step_up_sound
    {cur : ScaledInterval64} (hcur : cur.ValidNonneg)
    {k : ℕ} (hk153 : k + 1 < 2 ^ 53)
    {uHat : Model Bin64} (huFin : Model.isFinite uHat = true)
    (_huNn : 0 ≤ Model.toReal uHat)
    (hcurMem : cur.RealMem (poissonW k (Model.toReal uHat)))
    (hqLoFin : Model.isFinite (Model.div uHat (natToBinary64 (k + 1)) (mode := .down)) = true)
    (hqHiFin : Model.isFinite (Model.div uHat (natToBinary64 (k + 1)) (mode := .up)) = true)
    (hfacLoNn : 0 ≤ Model.toReal (Model.div uHat (natToBinary64 (k + 1)) (mode := .down)))
    (hresLoFin : Model.isFinite (scaledMul cur {
      lo := Model.div uHat (natToBinary64 (k + 1)) (mode := .down)
      hi := Model.div uHat (natToBinary64 (k + 1)) (mode := .up)
      exp2 := 0 }).lo = true)
    (hresHiFin : Model.isFinite (scaledMul cur {
      lo := Model.div uHat (natToBinary64 (k + 1)) (mode := .down)
      hi := Model.div uHat (natToBinary64 (k + 1)) (mode := .up)
      exp2 := 0 }).hi = true)
    (hresLoNn : 0 ≤ Model.toReal (scaledMul cur {
      lo := Model.div uHat (natToBinary64 (k + 1)) (mode := .down)
      hi := Model.div uHat (natToBinary64 (k + 1)) (mode := .up)
      exp2 := 0 }).lo) :
    let fac : ScaledInterval64 :=
      { lo := Model.div uHat (natToBinary64 (k + 1)) (mode := .down)
        hi := Model.div uHat (natToBinary64 (k + 1)) (mode := .up)
        exp2 := 0 }
    (scaledMul cur fac).ValidNonneg ∧
      (scaledMul cur fac).RealMem (poissonW (k + 1) (Model.toReal uHat)) := by
  intro fac
  have hkEx := binary64_ofNat_exact (k + 1) hk153 .nearest
  have hkNz : Model.toReal (natToBinary64 (k + 1)) ≠ 0 := by
    rw [hkEx.2]
    exact Nat.cast_ne_zero.mpr (Nat.succ_ne_zero k)
  have hkZero : Model.isZero (natToBinary64 (k + 1)) = false :=
    Bool.eq_false_iff.mpr (mt (Model.isZero_eq_true_iff_toReal_eq_zero _ hkEx.1).mp hkNz)
  have hqLo := isFinite_toReal_div_down_le huFin hkEx.1 hkZero hqLoFin
  have hqHi := isFinite_le_toReal_div_up huFin hkEx.1 hkZero hqHiFin
  rw [hkEx.2] at hqLo hqHi
  have hfacVal : fac.ValidNonneg := ⟨hqLoFin, hqHiFin, hfacLoNn, hqLo.trans hqHi⟩
  have hfacMem : fac.RealMem (Model.toReal uHat / ((k + 1 : ℕ) : ℝ)) := by
    simpa [fac, ScaledInterval64.RealMem] using And.intro hqLo hqHi
  rw [poissonW_succ k (Model.toReal uHat)]
  exact scaled_mul_sound hcur hfacVal hresLoFin hresHiFin hresLoNn hcurMem hfacMem

theorem poisson_tail_complement_directed_sound
    (K : ℕ) (u : ℝ) (pLo : ℕ → Model Bin64)
    (hpLo : ∀ k ≤ K, Model.toReal (pLo k) ≤ poissonW k u)
    (hFinSum : foldSumDownFinite (Model.zero Bin64 false) (List.ofFn fun k : Fin (K + 1) => pLo k.1))
    (hFinTail : Model.isFinite (Model.sub (Model.posOne Bin64)
      (listSumDown (List.ofFn fun k : Fin (K + 1) => pLo k.1)) (mode := .up)) = true) :
    poissonTail K u ≤ Model.toReal (Model.sub (Model.posOne Bin64)
      (listSumDown (List.ofFn fun k : Fin (K + 1) => pLo k.1)) (mode := .up)) := by
  let sumLo := listSumDown (List.ofFn fun k : Fin (K + 1) => pLo k.1)
  have hsumLoFin : Model.isFinite sumLo = true := foldSumDownFinite_isFinite_foldl _ _ hFinSum
  have hsumLe : Model.toReal sumLo ≤ ∑ k ∈ Finset.range (K + 1), poissonW k u :=
    listSumDown_ofFn_le (K + 1) (fun k => pLo k.1) (fun k => poissonW k u) hFinSum
      (fun k => hpLo k.1 (Nat.le_of_lt_succ k.isLt))
  have hsubUp := isFinite_le_toReal_sub_up (Model.isFinite_posOne Bin64) hsumLoFin hFinTail
  rw [Model.toReal_posOne] at hsubUp
  unfold poissonTail
  linarith

private lemma poissonW_summable_shift (c : ℕ) (u : ℝ) :
    Summable (fun r : ℕ => poissonW (c + r) u) := by
  convert (poissonW_summable u).comp_injective
    (fun _ _ (hab : c + _ = c + _) => Nat.add_left_cancel hab)
  rfl

private lemma poissonW_drop_geom_le (K : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    ∀ j : ℕ, poissonW (K + 1 + j) u ≤ poissonW K u * (u / ((K + 1 : ℕ) : ℝ)) ^ (j + 1)
  | 0 => by
      simp only [add_zero, Nat.zero_add, pow_one, poissonW_succ]
      rfl
  | j + 1 => by
      have ih := poissonW_drop_geom_le K hu j
      rw [show K + 1 + (j + 1) = (K + 1 + j) + 1 by omega, poissonW_succ]
      have hden : ((K + 1 : ℕ) : ℝ) ≤ ((K + 1 + j + 1 : ℕ) : ℝ) := by
        exact_mod_cast (by omega : K + 1 ≤ K + 1 + j + 1)
      have hdenPos : (0 : ℝ) < ((K + 1 : ℕ) : ℝ) := by positivity
      have hratio : u / ((K + 1 + j + 1 : ℕ) : ℝ) ≤ u / ((K + 1 : ℕ) : ℝ) :=
        div_le_div_of_nonneg_left hu hdenPos hden
      have hrNn : 0 ≤ u / ((K + 1 + j + 1 : ℕ) : ℝ) := div_nonneg hu (by positivity)
      calc
        poissonW (K + 1 + j) u * (u / ((K + 1 + j + 1 : ℕ) : ℝ))
            ≤ (poissonW K u * (u / ((K + 1 : ℕ) : ℝ)) ^ (j + 1)) * (u / ((K + 1 : ℕ) : ℝ)) :=
              mul_le_mul ih hratio hrNn (mul_nonneg (poissonW_nonneg K hu) (by positivity))
        _ = poissonW K u * (u / ((K + 1 : ℕ) : ℝ)) ^ (j + 2) := by rw [pow_succ]; ring

private lemma geometric_tail_tsum_le {f : ℕ → ℝ} {C u : ℝ} {K : ℕ}
    (hf_nn : ∀ j, 0 ≤ f j) (_hC_nn : 0 ≤ C) (hu : 0 ≤ u) (huLt : u < ((K + 1 : ℕ) : ℝ))
    (hf_le : ∀ j : ℕ, f j ≤ C * (u / ((K + 1 : ℕ) : ℝ)) ^ (j + 1)) :
    (∑' j : ℕ, f j) ≤ C * (u / (((K + 1 : ℕ) : ℝ) - u)) := by
  set r := u / ((K + 1 : ℕ) : ℝ)
  have hrNn : 0 ≤ r := div_nonneg hu (by positivity)
  have hrLt : r < 1 := (div_lt_one (by positivity : (0 : ℝ) < ((K + 1 : ℕ) : ℝ))).2 huLt
  have hgeomSum : Summable (fun j : ℕ => C * r ^ (j + 1)) :=
    ((summable_geometric_of_lt_one hrNn hrLt).mul_right r |>.congr (fun j => by rw [pow_succ])).mul_left C
  have hfSum : Summable f := Summable.of_nonneg_of_le hf_nn hf_le hgeomSum
  have htsum : (∑' j : ℕ, f j) ≤ ∑' j : ℕ, C * r ^ (j + 1) :=
    hfSum.tsum_le_tsum hf_le hgeomSum
  have hgeomVal : (∑' j : ℕ, C * r ^ (j + 1)) = C * (u / (((K + 1 : ℕ) : ℝ) - u)) := by
    have hpow : (fun j : ℕ => C * r ^ (j + 1)) = fun j : ℕ => (C * r) * r ^ j := by
      funext j; rw [pow_succ]; ring
    rw [hpow, tsum_mul_left, tsum_geometric_of_lt_one hrNn hrLt]
    have hK1 : ((K + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero K)
    have hsub : ((K + 1 : ℕ) : ℝ) - u ≠ 0 := sub_ne_zero.mpr huLt.ne'
    dsimp only [r]
    field_simp [hK1, hsub]
  exact htsum.trans_eq hgeomVal

private lemma poissonTail_step_le (K M : ℕ) (hKM : K ≤ M) {u : ℝ} (hu : 0 ≤ u) :
    poissonTail (M + 1) u ≤ poissonTail M u * (u / ((K + 1 : ℕ) : ℝ)) := by
  rw [poissonTail_eq_tsum_drop (M + 1) u, poissonTail_eq_tsum_drop M u]
  have hterm : ∀ r : ℕ, poissonW (M + 1 + 1 + r) u ≤
      poissonW (M + 1 + r) u * (u / ((K + 1 : ℕ) : ℝ)) := by
    intro r
    rw [show M + 1 + 1 + r = (M + 1 + r) + 1 by omega, poissonW_succ]
    have hden : ((K + 1 : ℕ) : ℝ) ≤ ((M + 1 + r + 1 : ℕ) : ℝ) := by
      exact_mod_cast (by omega : K + 1 ≤ M + 1 + r + 1)
    exact mul_le_mul_of_nonneg_left
      (div_le_div_of_nonneg_left hu (by positivity) hden) (poissonW_nonneg _ hu)
  have hsum1 : Summable (fun r : ℕ => poissonW (M + 1 + 1 + r) u) :=
    poissonW_summable_shift (M + 1 + 1) u
  have hsum2 : Summable (fun r : ℕ => poissonW (M + 1 + r) u) :=
    poissonW_summable_shift (M + 1) u
  exact (hsum1.tsum_le_tsum hterm (hsum2.mul_right _)).trans_eq tsum_mul_right

theorem poisson_tail_ratio_bound (K : ℕ) {u : ℝ} (hu : 0 ≤ u) (huLt : u < ((K + 1 : ℕ) : ℝ)) :
    (∑' j : ℕ, poissonW (K + 1 + j) u) ≤ poissonW K u * (u / (((K + 1 : ℕ) : ℝ) - u)) :=
  geometric_tail_tsum_le (fun j => poissonW_nonneg (K + 1 + j) hu) (poissonW_nonneg K hu) hu huLt
    (poissonW_drop_geom_le K hu)

theorem poisson_rel_norm_enclosure
    (K m₀ : ℕ) {u : ℝ} (hu : 0 ≤ u) (huLt : u < ((K + 1 : ℕ) : ℝ))
    (hm₀Pos : 0 < poissonW m₀ u)
    (mLo mHi : ℕ → Model Bin64)
    (S_lo_hat S_hi_plus_tail_hat : Model Bin64)
    (S_lo S_hi T_hi : ℝ)
    (hmLoFin : ∀ k ≤ K, Model.isFinite (mLo k) = true)
    (hmHiFin : ∀ k ≤ K, Model.isFinite (mHi k) = true)
    (hmLoBounds : ∀ k ≤ K, 0 ≤ Model.toReal (mLo k) ∧
      Model.toReal (mLo k) ≤ poissonW k u / poissonW m₀ u)
    (hmHiBounds : ∀ k ≤ K, poissonW k u / poissonW m₀ u ≤ Model.toReal (mHi k))
    (hSloPos : 0 < S_lo)
    (hSloLe : S_lo ≤ ∑ k ∈ Finset.range (K + 1), poissonW k u / poissonW m₀ u)
    (hShiGe : ∑ k ∈ Finset.range (K + 1), poissonW k u / poissonW m₀ u ≤ S_hi)
    (hThi : (poissonW K u / poissonW m₀ u) * (u / (((K + 1 : ℕ) : ℝ) - u)) ≤ T_hi)
    (hDenLoFin : Model.isFinite S_lo_hat = true)
    (hDenLoPos : 0 < Model.toReal S_lo_hat)
    (hDenLoZero : Model.isZero S_lo_hat = false)
    (hDenLoLe : Model.toReal S_lo_hat ≤ S_lo)
    (hDenHiFin : Model.isFinite S_hi_plus_tail_hat = true)
    (hDenHiZero : Model.isZero S_hi_plus_tail_hat = false)
    (hDenHiGe : S_hi + T_hi ≤ Model.toReal S_hi_plus_tail_hat)
    (hDivLoFin : ∀ k ≤ K, Model.isFinite (Model.div (mLo k) S_hi_plus_tail_hat (mode := .down)) = true)
    (hDivHiFin : ∀ k ≤ K, Model.isFinite (Model.div (mHi k) S_lo_hat (mode := .up)) = true) :
    ∀ k ≤ K,
      Model.toReal (Model.div (mLo k) S_hi_plus_tail_hat (mode := .down)) ≤ poissonW k u ∧
      poissonW k u ≤ Model.toReal (Model.div (mHi k) S_lo_hat (mode := .up)) := by
  have hSexact : (1 / poissonW m₀ u) =
      (∑ k ∈ Finset.range (K + 1), poissonW k u / poissonW m₀ u) +
        (∑' j : ℕ, poissonW (K + 1 + j) u) / poissonW m₀ u := by
    have hsplit := (poissonW_summable u).sum_add_tsum_nat_add (K + 1)
    rw [poissonW_tsum_eq_one u] at hsplit
    have hsumDiv : (∑ k ∈ Finset.range (K + 1), poissonW k u / poissonW m₀ u) =
        (∑ k ∈ Finset.range (K + 1), poissonW k u) / poissonW m₀ u := by
      rw [Finset.sum_div]
    have htailEq : (∑' j : ℕ, poissonW (K + 1 + j) u) =
        ∑' j : ℕ, poissonW (j + (K + 1)) u := tsum_congr fun j => by rw [add_comm]
    rw [hsumDiv, ← add_div, htailEq, hsplit]
  have htailDiv : (∑' j : ℕ, poissonW (K + 1 + j) u) / poissonW m₀ u ≤ T_hi := by
    have h1 : (∑' j : ℕ, poissonW (K + 1 + j) u) / poissonW m₀ u ≤
        (poissonW K u * (u / (((K + 1 : ℕ) : ℝ) - u))) / poissonW m₀ u :=
      div_le_div_of_nonneg_right (poisson_tail_ratio_bound K hu huLt) hm₀Pos.le
    calc
      (∑' j : ℕ, poissonW (K + 1 + j) u) / poissonW m₀ u
          ≤ (poissonW K u / poissonW m₀ u) * (u / (((K + 1 : ℕ) : ℝ) - u)) := by
            simpa [mul_div_right_comm] using h1
      _ ≤ T_hi := hThi
  have hSloExact : S_lo ≤ 1 / poissonW m₀ u := by
    have hnn : 0 ≤ (∑' j : ℕ, poissonW (K + 1 + j) u) / poissonW m₀ u :=
      div_nonneg (tsum_nonneg fun j => poissonW_nonneg (K + 1 + j) hu) hm₀Pos.le
    linarith [hSexact, hSloLe]
  have hShiExact : 1 / poissonW m₀ u ≤ S_hi + T_hi := by
    linarith [hSexact, hShiGe, htailDiv]
  have hDenHiPos : 0 < Model.toReal S_hi_plus_tail_hat := by
    have h1 : 0 < 1 / poissonW m₀ u := div_pos one_pos hm₀Pos
    linarith
  intro k hk
  have hkLoFin := hmLoFin k hk
  have hkHiFin := hmHiFin k hk
  have hkLoB := hmLoBounds k hk
  have hkHiB := hmHiBounds k hk
  have hdivDn := isFinite_toReal_div_down_le hkLoFin hDenHiFin hDenHiZero (hDivLoFin k hk)
  have hdivUp := isFinite_le_toReal_div_up hkHiFin hDenLoFin hDenLoZero (hDivHiFin k hk)
  have hPkEq : poissonW k u = (poissonW k u / poissonW m₀ u) / (1 / poissonW m₀ u) := by
    field_simp [hm₀Pos.ne']
  constructor
  · have hq1 : Model.toReal (mLo k) / Model.toReal S_hi_plus_tail_hat ≤
        (poissonW k u / poissonW m₀ u) / (1 / poissonW m₀ u) :=
      (div_le_div_of_nonneg_right hkLoB.2 hDenHiPos.le).trans
        (div_le_div_of_nonneg_left (div_nonneg (poissonW_nonneg k hu) hm₀Pos.le)
          (div_pos one_pos hm₀Pos) (hShiExact.trans hDenHiGe))
    linarith [hdivDn, hq1, hPkEq]
  · have hq2 : (poissonW k u / poissonW m₀ u) / (1 / poissonW m₀ u) ≤
        Model.toReal (mHi k) / Model.toReal S_lo_hat :=
      (div_le_div_of_nonneg_left (div_nonneg (poissonW_nonneg k hu) hm₀Pos.le)
        hDenLoPos (hDenLoLe.trans hSloExact)).trans
        (div_le_div_of_nonneg_right hkHiB hDenLoPos.le)
    linarith [hdivUp, hq2, hPkEq]

private lemma poissonTail_succ_drop_le (K : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    ∀ j : ℕ, poissonTail (K + 1 + j) u ≤ poissonTail K u * (u / ((K + 1 : ℕ) : ℝ)) ^ (j + 1) := by
  intro j
  induction j with
  | zero =>
      simpa using poissonTail_step_le K K le_rfl hu
  | succ m ih =>
      rw [show K + 1 + (m + 1) = (K + 1 + m) + 1 by omega]
      calc
        poissonTail ((K + 1 + m) + 1) u
            ≤ poissonTail (K + 1 + m) u * (u / ((K + 1 : ℕ) : ℝ)) :=
              poissonTail_step_le K (K + 1 + m) (by omega) hu
        _ ≤ (poissonTail K u * (u / ((K + 1 : ℕ) : ℝ)) ^ (m + 1)) * (u / ((K + 1 : ℕ) : ℝ)) :=
              mul_le_mul_of_nonneg_right ih (div_nonneg hu (by positivity))
        _ = poissonTail K u * (u / ((K + 1 : ℕ) : ℝ)) ^ (m + 2) := by rw [pow_succ]; ring

theorem poisson_cum_tail_ratio_bound (K : ℕ) {u : ℝ} (hu : 0 ≤ u) (huLt : u < ((K + 1 : ℕ) : ℝ)) :
    (∑' j : ℕ, poissonTail (K + 1 + j) u) ≤ poissonTail K u * (u / (((K + 1 : ℕ) : ℝ) - u)) := by
  have htailNn : 0 ≤ poissonTail K u := by
    rw [poissonTail_eq_tsum_drop]
    exact tsum_nonneg fun j => poissonW_nonneg (K + 1 + j) hu
  exact geometric_tail_tsum_le
    (fun j => by
      rw [poissonTail_eq_tsum_drop]
      exact tsum_nonneg fun r => poissonW_nonneg _ hu)
    htailNn hu huLt (poissonTail_succ_drop_le K hu)

/-! ## 4. Pure-kernel `LeanCert` transcendental and `p53` bounds -/

section KernelCertificates

set_option leancert.trust "kernel"

theorem cert_exp_neg_half_bounds :
    (60653065 : ℝ) / 10 ^ 8 ≤ Real.exp (-(1 / 2 : ℝ)) ∧
      Real.exp (-(1 / 2 : ℝ)) ≤ (60653066 : ℝ) / 10 ^ 8 := by
  constructor <;> interval_auto 25

theorem cert_exp_neg_one_bounds :
    (36787944 : ℝ) / 10 ^ 8 ≤ Real.exp (-1 : ℝ) ∧
      Real.exp (-1 : ℝ) ≤ (36787945 : ℝ) / 10 ^ 8 := by
  constructor <;> interval_auto 25

theorem cert_exp_neg_unit_interval :
    ∀ r ∈ Set.Icc (0 : ℝ) (1 / 2),
      (6065 : ℝ) / 10000 ≤ Real.exp (-r) ∧ Real.exp (-r) ≤ 1 := by
  leancert

theorem cert_poisson_peak_examples :
    poissonW 1 1 ≤ (36788 : ℝ) / 10 ^ 5 ∧
    poissonW 2 2 ≤ (27068 : ℝ) / 10 ^ 5 ∧
    poissonW 3 3 ≤ (22405 : ℝ) / 10 ^ 5 ∧
    poissonW 5 5 ≤ (17547 : ℝ) / 10 ^ 5 := by
  unfold poissonW
  norm_num [Nat.factorial]
  refine ⟨?_, ?_, ?_, ?_⟩
  · interval_auto 20
  · rw [show Real.exp (-2 : ℝ) * 4 / 2 = Real.exp (-2 : ℝ) * 4 * (1 / 2) by ring]
    interval_auto 20
  · rw [show Real.exp (-3 : ℝ) * 27 / 6 = Real.exp (-3 : ℝ) * 27 * (1 / 6) by ring]
    interval_auto 20
  · rw [show Real.exp (-5 : ℝ) * 3125 / 120 = Real.exp (-5 : ℝ) * 3125 * (1 / 120) by ring]
    interval_auto 25

theorem cert_p53_michaelis_menten_bound :
    ∀ x ∈ Set.Icc (0 : ℝ) 400, (170 * x) / (100 * x + 1) ≤ (17 : ℝ) / 10 := by
  intro x hx
  rw [div_le_iff₀ (by linarith [hx.1])]
  linarith [hx.1]

theorem cert_p53_steady1_width_and_tail :
    (791321305 : ℝ) / 18014398509481984 < (4393 : ℝ) / 10 ^ 11 ∧
      0 < (791321305 : ℝ) / 18014398509481984 +
            (8377467848822407 : ℝ) / 50000000000000000 ∧
      ((791321305 : ℝ) / 18014398509481984) /
          ((791321305 : ℝ) / 18014398509481984 +
            (8377467848822407 : ℝ) / 50000000000000000) <
        (2622 : ℝ) / 10 ^ 10 := by
  norm_num

end KernelCertificates

end PoissonTaylorCert
